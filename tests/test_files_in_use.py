"""Windows refuses to delete a file another program has open."""

from __future__ import annotations

import os
from contextlib import contextmanager

import pytest
from conftest import DIGEST_A, DIGEST_B, write_blob, write_manifest

from studiolink.files import explain, open_elsewhere
from studiolink.models import ImportMode

PROJECTOR = "sha256:" + "c" * 64


@pytest.fixture
def held_open(monkeypatch):
    """Hold a file open: really on Windows, simulated where that blocks nothing."""

    @contextmanager
    def _hold(path):
        if os.name == "nt":
            with path.open("rb"):
                yield
            return
        with monkeypatch.context() as patch:
            for module in ("syncer", "service"):
                patch.setattr(
                    f"studiolink.{module}.open_elsewhere",
                    lambda other: other == path,
                )
            yield

    return _hold


def files(root):
    return {path for path in root.rglob("*") if path.is_file()}


def write_bundle(config):
    layers = [
        {"mediaType": f"application/vnd.ollama.image.{role}", "digest": digest}
        for role, digest in (("model", DIGEST_A), ("projector", PROJECTOR))
    ]
    write_blob(config, PROJECTOR)
    return write_manifest(config, content={"layers": layers})


def test_sync_changes_nothing_while_the_old_import_is_in_use(library, held_open):
    config, service, _, _, _ = library
    service.sync(sync_all=True)
    root = config.lmstudio_models_dir
    before, records = files(root), service.state.get_all_records()
    (old,) = before
    write_blob(config, DIGEST_B)
    write_manifest(config, digest=DIGEST_B)

    with held_open(old):
        (result,) = service.sync(sync_all=True)

    assert result.status == "error"
    assert f"{old} is open in another program" in result.message
    # A new import here would be untracked if Ollama lost the model next.
    assert files(root) == before
    assert service.state.get_all_records() == records

    assert service.sync(sync_all=True)[0].status == "synced"
    assert len(files(root)) == 1 and not old.exists()


def test_an_open_file_that_stays_anyway_does_not_block_sync(library, held_open):
    config, service, _, _, _ = library
    write_manifest(config, tag="other")
    service.sync(sync_all=True, import_mode=ImportMode.DIRECT)
    (shared,) = files(config.lmstudio_models_dir)
    write_blob(config, DIGEST_B)
    write_manifest(config, digest=DIGEST_B)

    # The other tag still uses this file, so the re-pull does not delete it.
    with held_open(shared):
        results = service.sync(sync_all=True, import_mode=ImportMode.DIRECT)

    assert sorted(result.status for result in results) == ["skipped", "synced"]
    assert shared in files(config.lmstudio_models_dir)


def test_an_open_file_kept_for_a_users_link_does_not_block(library, held_open):
    config, service, _, manifest, _ = library
    service.sync(sync_all=True)
    root = config.lmstudio_models_dir
    (old,) = files(root)
    (root / "mine").mkdir()
    (root / "mine" / "model.gguf").symlink_to(old)
    write_blob(config, DIGEST_B)
    write_manifest(config, digest=DIGEST_B)

    with held_open(old):
        (result,) = service.sync(sync_all=True)

    assert result.status == "synced"
    assert old.exists()


def test_prune_keeps_a_whole_bundle_while_one_file_is_in_use(library, held_open):
    config, service, _, _, _ = library
    manifest = write_bundle(config)
    assert service.sync(sync_all=True)[0].status == "synced"
    root = config.lmstudio_models_dir
    before = files(root) | files(config.import_staging_dir)
    (model,) = [p for p in files(root) if not p.name.startswith("mmproj-")]
    manifest.unlink()

    with held_open(model):
        report = service.prune()

    assert files(root) | files(config.import_staging_dir) == before
    assert report.records_removed == ()
    failed = {item.path: item.reason for item in report.imports}
    assert "open in another program" in failed[model]
    assert not any(item.removed for item in (*report.imports, *report.aliases))

    assert service.prune().records_removed == ("llama3:1b",)
    assert not files(root) and not files(config.import_staging_dir)


@pytest.mark.skipif(os.name != "nt", reason="only Windows locks open files")
def test_the_check_agrees_with_what_windows_lets_us_delete(tmp_path):
    blob, link = tmp_path / "blob", tmp_path / "import.gguf"
    blob.write_bytes(b"GGUF")
    os.link(blob, link)
    before = link.stat()
    with link.open("rb"):
        assert open_elsewhere(link)
        with pytest.raises(PermissionError):
            link.unlink()
    assert not open_elsewhere(link)
    after = link.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    # Opened through its other name, say by Ollama, the import can still go.
    with blob.open("rb"):
        assert not open_elsewhere(link)
        link.unlink()
    assert not link.exists() and blob.exists()
    assert not open_elsewhere(link)


def windows_error(winerror, *paths):
    exc = OSError(13, "The system said no", *paths)
    if os.name == "nt":
        exc = OSError(13, "The system said no", paths[0], winerror, *paths[1:])
    else:
        exc.winerror = winerror
    return exc


def test_errors_say_what_to_do_and_show_plain_paths():
    path = r"C:\models\a.gguf"
    in_use = explain(windows_error(32, path))
    assert in_use.startswith(f"{path} is open in another program")
    assert "Developer Mode" in explain(windows_error(1314, path))
    assert explain(windows_error(5, path)) == f"The system said no: {path}"
    assert explain(ValueError("as is")) == "as is"
    assert explain(OSError("as is")) == "as is"
