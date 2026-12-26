import errno
import os
import types
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import (
    DIGEST_A,
    DIGEST_B,
    blob_filename,
    make_ollama_model,
    write_blob,
    write_manifest,
)

import studiolink.syncer as syncer_module
from studiolink.lmstudio_adapter import LMStudioError
from studiolink.models import (
    ArtifactRole,
    ImportMode,
    ImportResult,
    LinkMode,
    ModelReadiness,
)
from studiolink.ollama_adapter import OllamaAdapter
from studiolink.state import StateStore
from studiolink.syncer import (
    _ensure_import_alias,
    _format_import_message,
    same_file,
)


def scan_models(config):
    return OllamaAdapter(config).scan_models()


def sync_kwargs(**overrides):
    defaults = dict(
        link_mode=LinkMode.HARD_LINK,
        import_mode=ImportMode.ALIAS,
        dry_run=False,
    )
    defaults.update(overrides)
    return defaults


class TestHappyPath:
    def test_sync_creates_alias_and_record(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, repository="llama3", tag="1b", digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]

        results = syncer.sync([model], **sync_kwargs())

        assert results[0].status == "synced"
        alias = config.import_staging_dir / model.import_filename
        assert alias.exists()
        assert same_file(alias, model.blob_path)
        assert fake.calls[0]["source_path"] == str(alias)
        assert fake.calls[0]["user_repo"] == model.user_repo
        record = StateStore(config.state_file).get_record("llama3:1b")
        assert record is not None and record.digest == DIGEST_A
        assert record.import_alias_path == alias
        assert record.imported_model_path == (
            config.lmstudio_models_dir / model.user_repo / model.import_filename
        )

    def test_second_sync_skips(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)

        first = syncer.sync(scan_models(config), **sync_kwargs())
        second = syncer.sync(scan_models(config), **sync_kwargs())

        assert first[0].status == "synced"
        assert second[0].status == "skipped"
        assert len(fake.calls) == 1

    def test_direct_mode_imports_blob_path_without_alias(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]

        results = syncer.sync([model], **sync_kwargs(import_mode=ImportMode.DIRECT))

        assert results[0].status == "synced"
        assert fake.calls[0]["source_path"] == str(model.blob_path)
        assert not config.import_staging_dir.exists()
        # LM Studio only lists files with this extension.
        target = results[0].record.imported_model_path
        assert target.name == f"{model.blob_path.name}.gguf"
        assert target.samefile(model.blob_path)
        assert len(fake.list_models()) == 1

    @pytest.mark.parametrize("retry", list(ImportMode))
    def test_direct_import_without_gguf_extension_is_made_again(
        self, make_syncer, retry
    ):
        # 0.3.0 kept the blob name, so LM Studio never listed the import.
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        syncer.sync([model], **sync_kwargs(import_mode=ImportMode.DIRECT))
        record = syncer.state.get_record("llama3:1b")
        (artifact,) = record.artifacts
        old = artifact.imported_model_path.with_suffix("")
        artifact.imported_model_path.rename(old)
        artifact = replace(artifact, imported_model_path=old)
        syncer.state.upsert(replace(record, artifacts=(artifact,)))
        assert fake.list_models() == ()

        result = syncer.sync([model], **sync_kwargs(import_mode=retry))[0]

        assert result.status == "synced"
        assert not old.exists()
        assert len(fake.list_models()) == 1
        assert syncer.sync([model], **sync_kwargs())[0].status == "skipped"


class TestProjectorBundle:
    def test_sync_imports_model_and_projector_into_one_repository(self, make_syncer):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "synced"
        assert len(fake.calls) == 2
        assert {call["user_repo"] for call in fake.calls} == {model.import_user_repo}
        assert fake.calls[1]["source_path"].endswith(
            model.artifact_import_filename(model.artifacts[1])
        )
        assert "/mmproj-" in fake.calls[1]["source_path"].replace("\\", "/")
        record = StateStore(config.state_file).get_record(model.canonical_name)
        assert record is not None
        assert [artifact.role for artifact in record.artifacts] == [
            ArtifactRole.MODEL,
            ArtifactRole.PROJECTOR,
        ]
        assert all(
            artifact.imported_model_path is not None
            and artifact.imported_model_path.is_file()
            for artifact in record.artifacts
        )

    def test_waits_for_lm_studio_to_index_projector(self, make_syncer, monkeypatch):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]
        real_list = fake.list_models
        calls = 0

        def delayed_inventory():
            nonlocal calls
            calls += 1
            return () if calls == 1 else real_list()

        monkeypatch.setattr(fake, "list_models", delayed_inventory)
        monkeypatch.setattr(syncer_module.time, "sleep", lambda _: None)

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "synced"
        assert calls == 2

    def test_resync_rechecks_projector_inventory(self, make_syncer, monkeypatch):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]
        assert syncer.sync([model], **sync_kwargs())[0].status == "synced"
        fake.inventory_override = ()
        monkeypatch.setattr(syncer_module.time, "sleep", lambda _: None)

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "error"
        assert "vision-capable" in result.message

    def test_inventory_failure_is_reported_for_model(self, make_syncer, monkeypatch):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]

        def fail_inventory():
            raise LMStudioError("inventory unavailable", ["lms"], 1, "boom")

        monkeypatch.setattr(fake, "list_models", fail_inventory)

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "error"
        assert "inventory unavailable" in result.message
        record = StateStore(config.state_file).get_record(model.canonical_name)
        assert record is not None
        assert record.vision_confirmed is False

    def test_projector_failure_saves_progress_and_retry_resumes(self, make_syncer):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]
        projector_alias = config.import_staging_dir / model.artifact_import_filename(
            model.artifacts[1]
        )
        fake.fail_for = {str(projector_alias)}

        first = syncer.sync([model], **sync_kwargs())[0]

        assert first.status == "error"
        partial = StateStore(config.state_file).get_record(model.canonical_name)
        assert partial is not None
        assert [artifact.role for artifact in partial.artifacts] == [ArtifactRole.MODEL]

        fake.fail_for.clear()
        second = syncer.sync([model], **sync_kwargs())[0]

        assert second.status == "synced"
        assert len(fake.calls) == 3
        assert fake.calls[-1]["source_path"] == str(projector_alias)
        complete = StateStore(config.state_file).get_record(model.canonical_name)
        assert complete is not None and len(complete.artifacts) == 2
        assert complete.vision_confirmed is True

    def test_missing_projector_prevents_every_import(self, make_syncer):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "error"
        assert "ollama pull llava:1b" in result.message
        assert fake.calls == []

    def test_direct_mode_rejects_projector_bundle(self, make_syncer):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_manifest(
            config,
            repository="llava",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": DIGEST_A,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector_digest,
                    },
                ]
            },
        )
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)

        result = syncer.sync(
            scan_models(config),
            **sync_kwargs(import_mode=ImportMode.DIRECT),
        )[0]

        assert result.status == "error"
        assert "--direct is not supported" in result.message
        assert fake.calls == []


class TestCrossVolumeCopy:
    def test_copy_stages_on_ollama_volume_not_state_volume(
        self, make_syncer, monkeypatch
    ):
        syncer, config, _ = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        real_link = os.link

        def cross_volume_link(source, target, *args, **kwargs):
            if config.import_staging_dir in target.parents:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return real_link(source, target, *args, **kwargs)

        monkeypatch.setattr("studiolink.syncer.os.link", cross_volume_link)

        results = syncer.sync([model], **sync_kwargs(link_mode=LinkMode.COPY))

        assert results[0].status == "synced"
        assert results[0].record is not None
        assert results[0].record.imported_model_path.is_file()
        assert not (config.import_staging_dir / model.import_filename).exists()

    def test_copy_removes_reused_temporary_alias(self, make_syncer):
        syncer, config, _ = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        blob = write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        staging = config.ollama_models_dir / ".studiolink-imports"
        staging.mkdir(parents=True)
        alias = staging / model.import_filename
        os.link(blob, alias)

        results = syncer.sync([model], **sync_kwargs(link_mode=LinkMode.COPY))

        assert results[0].status == "synced"
        assert not alias.exists()


class TestHardLinksUnavailable:
    """Linux system-service installs: btrfs subvolumes or fs.protected_hardlinks."""

    def deny_links(self, monkeypatch, error):
        def denied(source, target, *args, **kwargs):
            raise OSError(error, os.strerror(error))

        monkeypatch.setattr("studiolink.syncer.os.link", denied)

    def test_symlink_mode_survives_protected_hardlinks(self, make_syncer, monkeypatch):
        syncer, config, _ = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        self.deny_links(monkeypatch, errno.EPERM)

        result = syncer.sync([model], **sync_kwargs(link_mode=LinkMode.SYMBOLIC_LINK))[
            0
        ]

        assert result.status == "synced", result.message
        alias = config.import_staging_dir / model.import_filename
        assert alias.is_symlink() and same_file(alias, model.blob_path)

    def test_explicit_hard_link_failure_suggests_alternatives(
        self, make_syncer, monkeypatch
    ):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        self.deny_links(monkeypatch, errno.EXDEV)

        result = syncer.sync(scan_models(config), **sync_kwargs())[0]

        assert result.status == "error"
        assert "--symbolic-link" in result.message
        assert "omit the flag" in result.message
        assert fake.calls == []

    def test_copy_falls_back_when_ollama_store_is_read_only(
        self, make_syncer, monkeypatch
    ):
        syncer, config, _ = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        beside_blobs = config.ollama_models_dir / ".studiolink-imports"
        real_mkdir = Path.mkdir

        def read_only_store(self, *args, **kwargs):
            if self == beside_blobs:
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            return real_mkdir(self, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", read_only_store)
        self.deny_links(monkeypatch, errno.EXDEV)

        result = syncer.sync([model], **sync_kwargs(link_mode=LinkMode.COPY))[0]

        assert result.status == "synced", result.message
        target = result.record.imported_model_path
        assert target.is_file() and not target.is_symlink()
        assert not same_file(target, model.blob_path)
        assert not beside_blobs.exists()
        assert not (config.import_staging_dir / model.import_filename).exists()

    def test_automatic_mode_keeps_a_working_import(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        models = scan_models(config)
        syncer.sync(models, **sync_kwargs(link_mode=LinkMode.SYMBOLIC_LINK))
        calls = len(fake.calls)

        result = syncer.sync(
            models, **sync_kwargs(link_mode=LinkMode.HARD_LINK), keep_existing_mode=True
        )[0]

        assert result.status == "skipped"
        assert len(fake.calls) == calls
        assert (
            StateStore(config.state_file).get_record(models[0].canonical_name).link_mode
            is LinkMode.SYMBOLIC_LINK
        )


class TestUnreadyModels:
    def test_stale_blob_errors_with_pull_hint(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)  # no blob written

        results = syncer.sync(scan_models(config), **sync_kwargs())

        assert results[0].status == "error"
        assert "ollama pull llama3:1b" in results[0].message
        assert fake.calls == []
        assert not results[0].record

    def test_invalid_model_errors(self, make_syncer):
        syncer, config, _ = make_syncer()
        model = make_ollama_model(
            gguf_valid=False,
            issues=("blob does not start with GGUF magic bytes",),
            blob_path=None,
        )
        results = syncer.sync([model], **sync_kwargs())
        assert results[0].status == "error"
        assert "not ready for import" in results[0].message


class TestDryRun:
    def test_dry_run_cleans_alias_and_skips_state(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]

        results = syncer.sync([model], **sync_kwargs(dry_run=True))

        assert results[0].status == "dry-run"
        assert fake.calls == []
        assert not (config.import_staging_dir / model.import_filename).exists()
        assert StateStore(config.state_file).get_all_records() == {}

    def test_dry_run_does_not_need_working_lms(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        fake.fail_for = {str(config.import_staging_dir / model.import_filename)}

        results = syncer.sync([model], **sync_kwargs(dry_run=True))

        assert results[0].status == "dry-run"
        assert not (config.import_staging_dir / model.import_filename).exists()


class TestFailureIsolation:
    def test_one_failure_does_not_abort_batch(self, make_syncer):
        # Regression: an LMStudioError used to propagate and abort the
        # remaining models in a `sync --all` batch.
        syncer, config, fake = make_syncer()
        write_manifest(config, repository="llama3", tag="1b", digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        write_manifest(config, repository="mistral", tag="7b", digest=DIGEST_B)
        write_blob(config, DIGEST_B)
        models = {m.canonical_name: m for m in scan_models(config)}
        fake.fail_for = {
            str(config.import_staging_dir / models["llama3:1b"].import_filename)
        }

        results = syncer.sync(
            [models["llama3:1b"], models["mistral:7b"]], **sync_kwargs()
        )

        assert [r.status for r in results] == ["error", "synced"]
        assert "boom" in results[0].message
        records = StateStore(config.state_file).get_all_records()
        assert set(records) == {"mistral:7b"}

    def test_timeout_is_isolated_per_model(self, make_syncer):
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        fake.timeout_for = {str(config.import_staging_dir / model.import_filename)}

        results = syncer.sync([model], **sync_kwargs())

        assert results[0].status == "error"
        assert "timed out" in results[0].message


class TestAliasReuse:
    def test_repull_relinks_alias_to_new_blob(self, make_syncer):
        # Regression for the silent-stale-import bug: after re-pulling a
        # model under the same name, the import must use the NEW blob.
        syncer, config, fake = make_syncer()
        write_manifest(config, repository="llama3", tag="1b", digest=DIGEST_A)
        blob_a = write_blob(config, DIGEST_A)

        first = syncer.sync(scan_models(config), **sync_kwargs())
        assert first[0].status == "synced"
        alias_a = config.import_staging_dir / first[0].record.import_alias_path.name
        assert same_file(alias_a, blob_a)

        # Ollama re-pulls the same tag with new content.
        write_manifest(config, repository="llama3", tag="1b", digest=DIGEST_B)
        blob_b = write_blob(config, DIGEST_B)
        model = scan_models(config)[0]
        assert model.import_filename != first[0].record.import_alias_path.name

        second = syncer.sync([model], **sync_kwargs())

        assert second[0].status == "synced"
        alias_b = config.import_staging_dir / model.import_filename
        assert alias_b.exists()
        assert same_file(alias_b, blob_b)
        assert fake.calls[-1]["source_path"] == str(alias_b)

    def test_stale_alias_file_is_replaced(self, make_config):
        config = make_config()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]

        config.import_staging_dir.mkdir(parents=True)
        alias = config.import_staging_dir / model.import_filename
        alias.write_bytes(b"not a hard link to the blob")

        alias_path, created = _ensure_import_alias(model, config.import_staging_dir)

        assert created is True
        assert alias_path == alias
        assert same_file(alias, model.blob_path)

    def test_matching_alias_is_reused(self, make_config):
        config = make_config()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]

        config.import_staging_dir.mkdir(parents=True)
        alias = config.import_staging_dir / model.import_filename
        os.link(model.blob_path, alias)

        alias_path, created = _ensure_import_alias(model, config.import_staging_dir)

        assert created is False
        assert alias_path == alias

    def test_missing_blob_raises(self, make_config):
        config = make_config()
        model = make_ollama_model(blob_path=None)
        try:
            _ensure_import_alias(model, config.import_staging_dir)
        except RuntimeError as exc:
            assert "No blob path" in str(exc)
        else:
            raise AssertionError("expected RuntimeError")


class TestImportMessage:
    def test_uses_last_output_line(self):
        result = ImportResult(
            command=("lms",),
            stdout="Importing...\nCopied 3 files",
            stderr="",
            return_code=0,
        )
        assert _format_import_message(result) == "Copied 3 files"

    def test_falls_back_to_stderr(self):
        result = ImportResult(
            command=("lms",), stdout="", stderr="warned", return_code=0
        )
        assert _format_import_message(result) == "warned"

    def test_default_message(self):
        result = ImportResult(command=("lms",), stdout="", stderr="", return_code=0)
        assert _format_import_message(result) == "imported successfully"


class TestStateDurability:
    def test_record_saved_after_each_model(self, make_syncer):
        # A crash mid-batch must not lose already-imported models.
        syncer, config, fake = make_syncer()
        write_manifest(config, repository="llama3", tag="1b", digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        write_manifest(config, repository="mistral", tag="7b", digest=DIGEST_B)
        write_blob(config, DIGEST_B)
        models = {m.canonical_name: m for m in scan_models(config)}
        fake.fail_for = {
            str(config.import_staging_dir / models["llama3:1b"].import_filename)
        }

        syncer.sync([models["llama3:1b"], models["mistral:7b"]], **sync_kwargs())

        # Even though the batch "failed" on model 1, model 2's record persisted
        # after its own import.
        assert set(StateStore(config.state_file).get_all_records()) == {"mistral:7b"}


class TestReadinessOfSyncedModels:
    def test_sync_result_carries_model(self, make_syncer):
        syncer, config, _ = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        results = syncer.sync([model], **sync_kwargs())
        assert results[0].model is model
        assert results[0].model.readiness is ModelReadiness.READY


def test_failed_alias_replacement_preserves_previous_link(make_syncer, monkeypatch):
    syncer, config, _ = make_syncer()
    write_manifest(config)
    blob = write_blob(config, DIGEST_A)
    model = scan_models(config)[0]
    alias, _ = _ensure_import_alias(model, config.import_staging_dir)
    old_inode = alias.stat().st_ino
    blob.unlink()
    write_blob(config, DIGEST_A)

    def denied(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(os, "link", denied)
    result = syncer.sync(scan_models(config), **sync_kwargs())
    assert result[0].status == "error"
    assert alias.stat().st_ino == old_inode


class TestAliasFilesystemErrors:
    def test_blocked_staging_dir_is_per_model_error(self, make_syncer):
        # Regression: PermissionError/FileExistsError from mkdir() or the
        # stale-alias unlink() escaped _sync_one and aborted the whole batch.
        syncer, config, fake = make_syncer()
        write_manifest(config, repository="m1", tag="1b", digest=DIGEST_A)
        write_manifest(config, repository="m2", tag="1b", digest=DIGEST_B)
        write_blob(config, DIGEST_A)
        write_blob(config, DIGEST_B)
        config.import_staging_dir.parent.mkdir(parents=True, exist_ok=True)
        config.import_staging_dir.write_text("a file, not a directory")

        results = syncer.sync(scan_models(config), **sync_kwargs())

        assert [result.status for result in results] == ["error", "error"]
        assert all("import alias" in result.message for result in results)
        assert fake.calls == []

    def test_stale_alias_replacement_failure_is_per_model_error(
        self, make_syncer, monkeypatch
    ):
        # Stale aliases are replaced atomically rather than unlinked first, so
        # the failure point is the replace; it must still stay per-model.
        syncer, config, fake = make_syncer()
        write_manifest(config, digest=DIGEST_A)
        write_blob(config, DIGEST_A)
        model = scan_models(config)[0]
        config.import_staging_dir.mkdir(parents=True)
        stale = config.import_staging_dir / model.import_filename
        stale.write_bytes(b"stale content")

        def denied(source, target, *args, **kwargs):
            if Path(target) == stale:
                raise PermissionError(1, "Operation not permitted")
            return real_replace(source, target, *args, **kwargs)

        real_replace = os.replace
        monkeypatch.setattr(syncer_module.os, "replace", denied)

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "error"
        assert "import alias" in result.message
        assert stale.read_bytes() == b"stale content"
        assert fake.calls == []

    def test_zero_inode_files_never_compare_equal(self, tmp_path, monkeypatch):
        # Filesystems without file ids (FAT/exFAT) report st_ino == 0 for
        # every file; identity must be treated as unknowable rather than
        # matching every file on the volume (stale-weight reuse risk).
        left = tmp_path / "a.gguf"
        right = tmp_path / "b.gguf"
        left.write_bytes(b"GGUFsame-size")
        right.write_bytes(b"GGUFsame-size")
        real_stat = os.stat

        def inodeless_stat(path, *args, **kwargs):
            st = real_stat(path, *args, **kwargs)
            return types.SimpleNamespace(
                st_dev=st.st_dev,
                st_ino=0,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
            )

        monkeypatch.setattr(Path, "stat", inodeless_stat)

        assert same_file(left, right) is False
        assert same_file(left, left) is False


def write_bundle(config, model_digest, projector_digest, *, model_first, tag="1b"):
    layers = [
        {"mediaType": "application/vnd.ollama.image.model", "digest": model_digest},
        {
            "mediaType": "application/vnd.ollama.image.projector",
            "digest": projector_digest,
        },
    ]
    if not model_first:
        layers.reverse()
    write_manifest(config, repository="llava", tag=tag, content={"layers": layers})


class TestProjectorFirstManifests:
    def test_projector_first_manifest_imports_model_first(self, make_syncer):
        # Regression: a partial record persisted before the model artifact
        # made primary_artifact raise StopIteration and abort the batch.
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_bundle(config, DIGEST_A, projector_digest, model_first=False)
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "synced"
        assert [artifact["user_repo"] for artifact in fake.calls] == [
            model.import_user_repo
        ] * 2
        assert fake.calls[0]["source_path"].endswith(model.import_filename)
        record = StateStore(config.state_file).get_record(model.canonical_name)
        assert record is not None
        assert [artifact.role for artifact in record.artifacts] == [
            ArtifactRole.MODEL,
            ArtifactRole.PROJECTOR,
        ]

    def test_failed_model_import_in_projector_first_batch_continues(self, make_syncer):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_bundle(config, DIGEST_A, projector_digest, model_first=False)
        write_manifest(config, repository="mistral", tag="7b", digest=DIGEST_B)
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        write_blob(config, DIGEST_B)
        models = {m.canonical_name: m for m in scan_models(config)}
        fake.fail_for = {
            str(config.import_staging_dir / models["llava:1b"].import_filename)
        }

        results = syncer.sync(
            [models["llava:1b"], models["mistral:7b"]], **sync_kwargs()
        )

        assert results[0].status == "error"
        assert results[0].record is None  # no projector-only partial persisted
        assert results[1].status == "synced"
        records = StateStore(config.state_file).get_all_records()
        assert set(records) == {"mistral:7b"}


class TestBundleCoLocation:
    """A changed sibling digest changes import_user_repo; both artifacts must
    end up in the new bundle directory or LM Studio cannot pair them."""

    def test_changed_model_digest_reimports_whole_bundle(self, make_syncer):
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_bundle(config, DIGEST_A, projector_digest, model_first=True)
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]
        assert syncer.sync([model], **sync_kwargs())[0].status == "synced"

        write_blob(config, DIGEST_B)
        write_bundle(config, DIGEST_B, projector_digest, model_first=True)
        model = scan_models(config)[0]

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "synced"
        new_repo = model.import_user_repo
        assert [call["user_repo"] for call in fake.calls[2:]] == [new_repo, new_repo]
        record = StateStore(config.state_file).get_record("llava:1b")
        assert record is not None
        assert all(
            artifact.imported_model_path is not None
            and artifact.imported_model_path.parent
            == config.lmstudio_models_dir / new_repo
            for artifact in record.artifacts
        )

    def test_changed_projector_digest_reimports_whole_bundle(self, make_syncer):
        # The dangerous direction: the unchanged model must move to the new
        # bundle directory too, and vision must be confirmed against it.
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_bundle(config, DIGEST_A, projector_digest, model_first=True)
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]
        assert syncer.sync([model], **sync_kwargs())[0].status == "synced"

        new_projector = "sha256:" + "d" * 64
        write_blob(config, new_projector)
        write_bundle(config, DIGEST_A, new_projector, model_first=True)
        model = scan_models(config)[0]

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "synced"
        new_repo = model.import_user_repo
        assert [call["user_repo"] for call in fake.calls[2:]] == [new_repo, new_repo]
        assert fake.calls[3]["source_path"].endswith(
            model.artifact_import_filename(model.artifacts[1])
        )
        record = StateStore(config.state_file).get_record("llava:1b")
        assert record is not None
        assert all(
            artifact.imported_model_path is not None
            and artifact.imported_model_path.parent
            == config.lmstudio_models_dir / new_repo
            for artifact in record.artifacts
        )

    def test_synced_bundle_skips_when_blob_is_removed(self, make_syncer):
        # An intact LM Studio import needs nothing from Ollama; "already
        # synced" must win over the stale check for bundles too.
        syncer, config, fake = make_syncer()
        projector_digest = "sha256:" + "c" * 64
        write_bundle(config, DIGEST_A, projector_digest, model_first=True)
        write_blob(config, DIGEST_A)
        write_blob(config, projector_digest)
        model = scan_models(config)[0]
        assert syncer.sync([model], **sync_kwargs())[0].status == "synced"
        (config.ollama_blobs_dir / blob_filename(projector_digest)).unlink()

        result = syncer.sync([model], **sync_kwargs())[0]

        assert result.status == "skipped"
        assert len(fake.calls) == 2


class TestBundleLifecycle:
    """Verified imports, reclamation and copy reuse apply to every artifact."""

    PROJECTOR = "sha256:" + "c" * 64
    NEW_PROJECTOR = "sha256:" + "d" * 64

    def synced_bundle(self, make_syncer, **kwargs):
        syncer, config, fake = make_syncer()
        write_bundle(config, DIGEST_A, self.PROJECTOR, model_first=True)
        write_blob(config, DIGEST_A)
        write_blob(config, self.PROJECTOR)
        first = syncer.sync(scan_models(config), **sync_kwargs(**kwargs))[0]
        assert first.status == "synced"
        assert first.record is not None
        return syncer, config, fake, first.record

    def test_repull_reclaims_previous_bundle(self, make_syncer):
        syncer, config, _, old = self.synced_bundle(make_syncer)
        old_projector_blob = config.ollama_blobs_dir / blob_filename(self.PROJECTOR)
        write_blob(config, self.NEW_PROJECTOR)
        write_bundle(config, DIGEST_A, self.NEW_PROJECTOR, model_first=True)

        result = syncer.sync(scan_models(config), **sync_kwargs())[0]

        assert result.status == "synced"
        for artifact in old.artifacts:
            assert artifact.imported_model_path is not None
            assert not artifact.imported_model_path.exists()
        projector_alias = old.artifacts[1].import_alias_path
        assert not projector_alias.exists()
        assert old_projector_blob.stat().st_nlink == 1

    def test_failed_repull_keeps_previous_bundle_tracked(self, make_syncer):
        syncer, config, fake, old = self.synced_bundle(make_syncer)
        write_blob(config, self.NEW_PROJECTOR)
        write_bundle(config, DIGEST_A, self.NEW_PROJECTOR, model_first=True)
        model = scan_models(config)[0]
        new_alias = config.import_staging_dir / model.artifact_import_filename(
            model.artifacts[1]
        )
        fake.fail_for = {str(new_alias)}

        failed = syncer.sync([model], **sync_kwargs())[0]

        assert failed.status == "error"
        assert StateStore(config.state_file).get_record("llava:1b") == old
        assert all(
            artifact.imported_model_path is not None
            and artifact.imported_model_path.is_file()
            for artifact in old.artifacts
        )

        fake.fail_for.clear()
        retried = syncer.sync([model], **sync_kwargs())[0]

        assert retried.status == "synced"
        # The model imported by the failed attempt is verified and adopted.
        assert [call["source_path"] for call in fake.calls[4:]] == [str(new_alias)]
        assert not any(
            artifact.imported_model_path is not None
            and artifact.imported_model_path.exists()
            for artifact in old.artifacts
        )

    def test_copy_bundle_tags_share_copies(self, make_syncer):
        syncer, config, fake, first = self.synced_bundle(
            make_syncer, link_mode=LinkMode.COPY
        )
        write_bundle(config, DIGEST_A, self.PROJECTOR, model_first=True, tag="2b")
        second_model = next(model for model in scan_models(config) if model.tag == "2b")

        second = syncer.sync([second_model], **sync_kwargs(link_mode=LinkMode.COPY))[0]

        assert second.status == "synced"
        assert len(fake.calls) == 2
        assert second.record is not None
        for left, right in zip(first.artifacts, second.record.artifacts):
            assert left.imported_model_path is not None
            assert right.imported_model_path is not None
            assert left.imported_model_path != right.imported_model_path
            assert same_file(left.imported_model_path, right.imported_model_path)
            assert not same_file(right.imported_model_path, right.blob_path)

    def test_changed_projector_file_is_not_skipped(self, make_syncer):
        syncer, config, fake, record = self.synced_bundle(
            make_syncer, link_mode=LinkMode.COPY
        )
        projector = record.artifacts[1].imported_model_path
        assert projector is not None
        # Another size: a rewrite within one clock tick can keep the old mtime.
        projector.write_bytes(b"GGUF tampered")

        result = syncer.sync(
            scan_models(config), **sync_kwargs(link_mode=LinkMode.COPY)
        )[0]

        assert result.status == "error"
        assert "not verified" in result.message
        assert projector.read_bytes() == b"GGUF tampered"
