"""Recovery from half-finished imports, renumbered files and foreign leftovers."""

import errno
import json
import os
import shutil
from itertools import permutations
from pathlib import Path

import pytest
from conftest import DIGEST_A, DIGEST_B, write_blob, write_bundle, write_manifest

import studiolink.syncer as syncer_module
from studiolink.models import ImportMode, LinkMode
from studiolink.state import StateStore
from studiolink.syncer import Syncer
from studiolink.transactions import TRANSACTIONS

DIGEST_NEW_PROJECTOR = "sha256:" + "d" * 64

needs_permissions = pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="folder permissions do not bind Windows or root",
)


@pytest.fixture
def bundle(library):
    """A library holding only the vision model llava:1b."""
    config, service, adapter, manifest, _ = library
    manifest.unlink()
    write_bundle(config, DIGEST_A)
    return config, service, adapter


def disk_full_for_projector(real, position):
    def run(*args, **kwargs):
        if Path(args[position]).name.startswith("mmproj-"):
            raise OSError(errno.ENOSPC, "disk full")
        return real(*args, **kwargs)

    return run


def interrupted_import(config, marker: str) -> Path:
    work = config.lmstudio_models_dir / TRANSACTIONS / "import-x"
    work.mkdir(parents=True)
    (work / "a.gguf").write_bytes(b"GGUF" + b"0" * 8)
    (work / "owner.json").write_text(marker)
    return work


def published(config) -> list[Path]:
    root = config.lmstudio_models_dir
    return [
        path
        for path in root.rglob("*.gguf")
        if TRANSACTIONS not in path.relative_to(root).parts
    ]


def interrupted_check(service):
    return next(c for c in service.doctor() if c.name == "interrupted imports")


class TestHalfFinishedBundle:
    @pytest.mark.parametrize("retry", [LinkMode.HARD_LINK, None])
    def test_failed_conversion_can_be_retried(self, bundle, monkeypatch, retry):
        _, service, _ = bundle
        service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)
        with monkeypatch.context() as patch:
            clone = disk_full_for_projector(syncer_module.clone_or_copy, 1)
            patch.setattr(syncer_module, "clone_or_copy", clone)
            failed = service.sync(sync_all=True, link_mode=LinkMode.COPY)[0]
        assert failed.status == "error"

        again = service.sync(sync_all=True, link_mode=retry)[0]

        assert again.status != "error", again.message
        assert service.status()[0].display_status == "synced"

    @pytest.mark.parametrize(("before", "after"), permutations(LinkMode, 2))
    def test_prune_removes_a_half_converted_model(
        self, bundle, monkeypatch, before, after
    ):
        config, service, _ = bundle
        service.sync(sync_all=True, link_mode=before)
        with monkeypatch.context() as patch:
            broken = disk_full_for_projector(Syncer._replace_destination, 2)
            patch.setattr(Syncer, "_replace_destination", broken)
            failed = service.sync(sync_all=True, link_mode=after)[0]
        assert failed.status == "error"
        for path in list(config.ollama_manifests_dir.rglob("*")):
            if path.is_file():
                path.unlink()

        service.prune()

        assert published(config) == []
        assert StateStore(config.state_file).get_all_records() == {}

    def test_failed_repull_can_be_retried_in_another_mode(self, bundle, monkeypatch):
        config, service, adapter = bundle
        service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)
        manifest = next(
            p for p in config.ollama_manifests_dir.rglob("*") if p.is_file()
        )
        data = json.loads(manifest.read_text())
        data["layers"][1]["digest"] = DIGEST_NEW_PROJECTOR
        manifest.write_text(json.dumps(data))
        write_blob(config, DIGEST_NEW_PROJECTOR)
        with monkeypatch.context() as patch:
            broken = disk_full_for_projector(adapter.import_model, 0)
            patch.setattr(adapter, "import_model", broken)
            failed = service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)[0]
        assert failed.status == "error"

        again = service.sync(sync_all=True, link_mode=LinkMode.COPY)[0]

        assert again.status != "error", again.message


def test_copy_survives_inode_renumbering(library):
    """An exFAT remount keeps contents, size and mtime but gives new inodes."""
    config, service, _, _, _ = library
    service.sync(sync_all=True, link_mode=LinkMode.COPY)
    target = next(config.lmstudio_models_dir.rglob("*.gguf"))
    before = target.stat()
    twin = target.with_name("twin")
    shutil.copyfile(target, twin)
    os.utime(twin, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(twin, target)
    assert target.stat().st_ino != before.st_ino

    assert service.status()[0].display_status == "synced"
    result = service.sync(sync_all=True, link_mode=LinkMode.COPY)[0]
    assert result.status == "skipped", result.message
    # The new identity is recorded, so later checks are cheap again.
    record = StateStore(config.state_file).get_all_records()["llama3:1b"]
    recorded = record.artifacts[0].imported_identity
    assert recorded is not None and recorded[1] == target.stat().st_ino


@pytest.mark.parametrize("recorded", list(LinkMode))
@pytest.mark.parametrize("requested", [LinkMode.HARD_LINK, LinkMode.SYMBOLIC_LINK])
def test_users_own_copy_at_an_import_path_is_left_alone(library, recorded, requested):
    """Someone made the import a real file to keep the model without Ollama."""
    config, service, _, manifest, blob = library
    service.sync(sync_all=True, link_mode=recorded)
    (target,) = published(config)
    data = target.read_bytes()
    target.unlink()
    target.write_bytes(data)
    mine = target.stat().st_ino

    result = service.sync(sync_all=True, link_mode=requested)[0]

    assert result.status == "error"
    assert "not verified" in result.message
    assert not target.is_symlink() and target.stat().st_ino == mine

    manifest.unlink()
    blob.unlink()
    service.prune()
    assert target.read_bytes() == data


def test_failed_cleanup_can_be_retried_in_another_mode(library, monkeypatch):
    config, service, _, manifest, _ = library
    service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)
    (old,) = published(config)
    write_blob(config, DIGEST_B)
    manifest.unlink()
    write_manifest(config, digest=DIGEST_B)
    with monkeypatch.context() as patch:

        def busy(*args, **kwargs):
            raise PermissionError(errno.EACCES, "busy")

        patch.setattr(syncer_module, "remove_import", busy)
        failed = service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)[0]
    assert failed.status == "error"

    again = service.sync(sync_all=True, link_mode=LinkMode.COPY)[0]

    assert again.status == "synced", again.message
    assert not old.exists() and len(published(config)) == 1


def test_direct_file_of_another_tag_is_not_rewritten(library):
    config, service, _, _, _ = library
    write_manifest(config, tag="other")  # same weights, so the same --direct file
    names = {"model_names": ["llama3:other"]}
    service.sync(**names, link_mode=LinkMode.HARD_LINK)
    service.sync(
        model_names=["llama3:1b"],
        link_mode=LinkMode.COPY,
        import_mode=ImportMode.DIRECT,
    )
    shared = next(p for p in published(config) if p.name.startswith("sha256-"))
    before = shared.stat().st_ino

    result = service.sync(
        **names, link_mode=LinkMode.HARD_LINK, import_mode=ImportMode.DIRECT
    )[0]

    assert "not verified" in result.message or result.status == "skipped"
    assert shared.stat().st_ino == before


def test_repull_of_direct_import_keeps_a_blob_another_ollama_model_uses(library):
    config, service, _, _, blob = library
    write_manifest(config, tag="other")  # shares the blob, never synced
    service.sync(model_names=["llama3:1b"], import_mode=ImportMode.DIRECT)
    write_blob(config, DIGEST_B)
    write_manifest(config, digest=DIGEST_B)

    result = service.sync(model_names=["llama3:1b"], import_mode=ImportMode.DIRECT)[0]

    assert result.status == "synced", result.message
    assert blob.is_file()


class TestInterruptedImports:
    @needs_permissions
    @pytest.mark.parametrize("mode", [0o000, 0o500])
    def test_inaccessible_leftover_is_reported_not_fatal(self, library, mode):
        config, service, _, _, _ = library
        work = interrupted_import(config, json.dumps({"filename": "a.gguf"}))
        work.chmod(mode)
        try:
            result = service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)[0]
            check = interrupted_check(service)
        finally:
            work.chmod(0o755)

        assert result.status == "synced", result.message
        assert not check.ok

    @needs_permissions
    @pytest.mark.parametrize("mode", [LinkMode.HARD_LINK, LinkMode.COPY])
    def test_inaccessible_leftover_does_not_strand_old_weights(self, library, mode):
        config, service, _, manifest, _ = library
        service.sync(sync_all=True, link_mode=mode)
        (old,) = published(config)
        work = interrupted_import(config, json.dumps({"filename": "a.gguf"}))
        work.chmod(0o000)
        try:
            write_blob(config, DIGEST_B)
            write_manifest(config, digest=DIGEST_B)
            result = service.sync(sync_all=True, link_mode=mode)[0]
            assert result.status == "synced", result.message
            assert not old.exists()

            manifest.unlink()
            service.prune()
            assert published(config) == []
        finally:
            work.chmod(0o755)

    def test_leftover_with_unreadable_marker_is_kept_and_reported(self, library):
        config, service, _, _, _ = library
        work = interrupted_import(config, "")
        service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)
        service.prune()

        assert (work / "a.gguf").exists()
        assert not interrupted_check(service).ok

    def test_doctor_reports_symlinked_transaction_folder(self, library, tmp_path):
        config, service, _, _, _ = library
        config.lmstudio_models_dir.mkdir(parents=True)
        (tmp_path / "elsewhere").mkdir()
        (config.lmstudio_models_dir / TRANSACTIONS).symlink_to(
            tmp_path / "elsewhere", target_is_directory=True
        )

        assert not interrupted_check(service).ok

    def test_symlinked_leftover_is_never_entered(self, library, tmp_path):
        config, service, _, _, _ = library
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "a.gguf").write_bytes(b"GGUF")
        (outside / "owner.json").write_text(json.dumps({"filename": "a.gguf"}))
        root = config.lmstudio_models_dir / TRANSACTIONS
        root.mkdir(parents=True)
        (root / "import-x").symlink_to(outside, target_is_directory=True)

        service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)
        service.prune()

        assert sorted(p.name for p in outside.iterdir()) == ["a.gguf", "owner.json"]
