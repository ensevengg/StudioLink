"""One `lms ls` inventory per sync, shared by vision bundles until files change."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeLMStudio, write_blob, write_manifest

import studiolink.syncer as syncer_module
from studiolink.files import destination_path
from studiolink.lmstudio_adapter import LMStudioError
from studiolink.models import ImportMode, LinkMode, LMStudioModel
from studiolink.ollama_adapter import OllamaAdapter
from studiolink.state import StateStore
from studiolink.syncer import INVENTORY_ATTEMPTS, Syncer

MODEL_TYPE = "application/vnd.ollama.image.model"
PROJECTOR_TYPE = "application/vnd.ollama.image.projector"


def _digest(char: str, index: int, generation: int = 0) -> str:
    return "sha256:" + f"{char}{generation:02d}{index:04d}".ljust(64, char)


def add_bundle(
    config, name: str, index: int, generation: int = 0, tag: str = "1b"
) -> None:
    model, projector = _digest("a", index, generation), _digest("b", index, generation)
    write_manifest(
        config,
        repository=name,
        tag=tag,
        content={
            "layers": [
                {"mediaType": MODEL_TYPE, "digest": model},
                {"mediaType": PROJECTOR_TYPE, "digest": projector},
            ]
        },
    )
    write_blob(config, model)
    write_blob(config, projector)


def add_plain(config, name: str, index: int) -> None:
    digest = _digest("c", index)
    write_manifest(
        config,
        repository=name,
        content={"layers": [{"mediaType": MODEL_TYPE, "digest": digest}]},
    )
    write_blob(config, digest)


def scan(config):
    return OllamaAdapter(config).scan_report().models


def _snapshot(root: Path) -> dict[str, tuple[int, int, int]]:
    files = {}
    for directory, _, names in os.walk(root):
        for name in names:
            path = os.path.join(directory, name)
            info = os.lstat(path)
            files[path] = (info.st_ino, info.st_size, info.st_mtime_ns)
    return files


class LibraryLMStudio(FakeLMStudio):
    """Indexes the library like LM Studio, with refusals and indexing lag.

    Every inventory remembers the library as it was when it was taken, and
    every positive confirmation is checked against the library as it is now:
    a confirmation from an inventory older than any library change is stale.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.refused: set[str] = set()  # LM Studio repos, e.g. "ollama/x--bundle-..."
        self.refused_names: set[str] = set()  # Ollama repositories, any digest
        self.lag = 0
        self.fail = False
        self.ls_calls = 0
        self._clock = 0  # Like ls_calls, but never reset by tests.
        self._seen: dict[tuple[str, int], int] = {}  # Visible from this clock.
        self._snapshots: dict[int, tuple[tuple, dict]] = {}
        self.confirmed = 0
        self.stale: list[str] = []

    def list_models(self) -> tuple[LMStudioModel, ...]:
        self.ls_calls += 1
        self._clock += 1
        if self.fail:
            raise LMStudioError("inventory unavailable")
        root = self.config.lmstudio_models_dir
        snapshot = _snapshot(root) if root.exists() else {}
        visible = []
        for item in super().list_models():
            path = root / item.path
            key = (item.path, os.lstat(path).st_ino)
            if self._clock < self._seen.setdefault(key, self._clock + self.lag):
                continue  # Not indexed yet.
            refused = any(
                item.path.startswith(repo + "/") for repo in self.refused
            ) or any(f"/{name}--bundle-" in item.path for name in self.refused_names)
            visible.append(
                LMStudioModel(path=item.path, vision=item.vision and not refused)
            )
        inventory = tuple(visible)
        # Keep the tuple alive so its id is never reused by another one.
        self._snapshots[id(inventory)] = (inventory, snapshot)
        return inventory

    def check(self, record, root, inventory) -> None:
        entry = self._snapshots.get(id(inventory))
        assert entry is not None, "confirmed from an inventory nobody fetched"
        now = _snapshot(root)
        if entry[1] != now:
            changed = sorted(
                path
                for path in set(entry[1]) | set(now)
                if entry[1].get(path) != now.get(path)
            )
            self.stale.append(f"{record.canonical_name}: {changed[:3]}")
        self.confirmed += 1


def watch_reclaims(monkeypatch, lms: LibraryLMStudio) -> None:
    """Fail a test when a bundle reclaims without listing during its own check."""
    listed: dict[str, bool] = {}
    confirm, reclaim = Syncer._confirm_bundle, Syncer._reclaim

    def confirm_bundle(self, model, record, status, message):
        start = lms._clock
        result = confirm(self, model, record, status, message)
        listed[record.canonical_name] = lms._clock > start
        return result

    def reclaim_files(self, existing, record, records):
        if len(record.artifacts) > 1 and not listed.pop(record.canonical_name, False):
            lms.stale.append(
                f"{record.canonical_name}: reclaimed on a shared inventory"
            )
        return reclaim(self, existing, record, records)

    monkeypatch.setattr(Syncer, "_confirm_bundle", confirm_bundle)
    monkeypatch.setattr(Syncer, "_reclaim", reclaim_files)


@pytest.fixture
def env(make_config, monkeypatch):
    config = make_config()
    lms = LibraryLMStudio(config)
    sleeps: list[float] = []
    monkeypatch.setattr(syncer_module.time, "sleep", sleeps.append)
    real = syncer_module.bundle_is_indexed

    def checked(record, root, inventory):
        indexed = real(record, root, inventory)
        if indexed:
            lms.check(record, root, inventory)
        return indexed

    monkeypatch.setattr(syncer_module, "bundle_is_indexed", checked)
    watch_reclaims(monkeypatch, lms)
    syncer = Syncer(config, lms, StateStore(config.state_file))
    yield config, lms, syncer, sleeps
    assert lms.stale == [], "a confirmation rested on a stale inventory"


def run(syncer, config, mode=LinkMode.HARD_LINK):
    return syncer.sync(scan(config), mode, ImportMode.ALIAS, False)


def repo_of(config, name: str) -> str:
    return next(m for m in scan(config) if m.repository == name).import_user_repo


def statuses(results) -> dict[str, str]:
    return {result.model.repository: result.status for result in results}


@pytest.mark.parametrize("bundles", [1, 5])
def test_noop_sync_lists_once(env, bundles):
    config, lms, syncer, sleeps = env
    for index in range(bundles):
        add_bundle(config, f"vis{index}", index)
    add_plain(config, "plain", 0)
    assert set(statuses(run(syncer, config)).values()) == {"synced"}
    lms.ls_calls = 0

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"skipped"}
    assert lms.ls_calls == 1
    assert sleeps == []


def test_fresh_bundles_share_an_inventory_after_the_last_import(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"synced"}
    # They replace nothing, so one listing after the last import answers all.
    assert lms.ls_calls == 1
    assert sleeps == []
    assert lms.confirmed == 3
    records = StateStore(config.state_file).get_all_records()
    assert all(record.vision_confirmed for record in records.values())


@pytest.mark.parametrize("refused", [(0,), (1,), (2,), (0, 2), (0, 1, 2)])
def test_mixed_refused_and_good_bundles_in_any_order(env, refused):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    lms.refused = {repo_of(config, f"vis{index}") for index in refused}
    lms.ls_calls = 0
    sleeps.clear()

    results = run(syncer, config)

    assert statuses(results) == {
        f"vis{index}": "error" if index in refused else "skipped" for index in range(3)
    }
    assert all("vision-capable" in r.message for r in results if r.status == "error")
    assert lms.ls_calls == INVENTORY_ATTEMPTS
    assert len(sleeps) == INVENTORY_ATTEMPTS - 1


def test_bundle_indexed_late_is_confirmed(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    lms.lag = 3

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"synced"}
    # The new bundles are checked together after the last import, so they
    # wait out the lag once: 4 listings, 3 sleeps.
    assert lms.ls_calls == 4
    assert len(sleeps) == 3


def test_inventory_failure_is_not_cached(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    lms.fail = True
    lms.ls_calls = 0

    results = run(syncer, config)

    assert all("inventory unavailable" in result.message for result in results)
    assert lms.ls_calls == 3  # One try per bundle.
    assert sleeps == []
    lms.fail = False
    lms.ls_calls = 0
    # The unconfirmed records are re-verified ("synced"); each then runs a
    # reclaim, which discards the inventory, so each lists again.
    assert set(statuses(run(syncer, config)).values()) == {"synced"}
    assert lms.ls_calls == 3


def test_two_syncs_on_one_syncer_do_not_share_an_inventory(env):
    config, lms, syncer, sleeps = env
    add_bundle(config, "vis0", 0)
    run(syncer, config)
    lms.refused = {repo_of(config, "vis0")}
    run(syncer, config)  # Uses up the whole budget.
    lms.ls_calls = 0
    sleeps.clear()

    assert statuses(run(syncer, config)) == {"vis0": "error"}
    assert lms.ls_calls == INVENTORY_ATTEMPTS
    lms.refused = set()
    lms.ls_calls = 0

    assert statuses(run(syncer, config)) == {"vis0": "synced"}
    assert lms.ls_calls == 1


def test_repull_forces_a_new_inventory(env):
    config, lms, syncer, _ = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    old = [repo_of(config, f"vis{index}") for index in range(3)]
    for index in range(3):
        add_bundle(config, f"vis{index}", index, generation=1)
    lms.ls_calls = 0

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"synced"}
    assert lms.ls_calls == 3
    assert lms.confirmed >= 3
    root = config.lmstudio_models_dir
    assert not any((root / repo).exists() for repo in old)


def test_refused_repull_keeps_previous_bundle(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    previous = StateStore(config.state_file).get_all_records().get("vis0:1b")
    assert previous is not None
    add_bundle(config, "vis0", 0, generation=1)
    add_bundle(config, "vis1", 1, generation=1)
    lms.refused = {repo_of(config, "vis0")}

    results = statuses(run(syncer, config))

    assert results == {"vis0": "error", "vis1": "synced"}
    assert StateStore(config.state_file).get_all_records().get("vis0:1b") == previous
    assert all(
        artifact.imported_model_path is not None
        and artifact.imported_model_path.is_file()
        for artifact in previous.artifacts
    )

    # Once LM Studio indexes the new bundle, a retry adopts it without
    # another import and only then reclaims the previous one.
    lms.refused = set()
    calls = len(lms.calls)
    assert statuses(run(syncer, config)) == {"vis0": "synced", "vis1": "skipped"}
    assert len(lms.calls) == calls
    assert not any(
        artifact.imported_model_path is not None
        and artifact.imported_model_path.exists()
        for artifact in previous.artifacts
    )


def test_refused_conversion_records_the_new_mode(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    run(syncer, config)
    lms.refused = {repo_of(config, "vis0")}

    assert statuses(run(syncer, config, LinkMode.COPY)) == {"vis0": "error"}
    # The files are copies now, so the kept record must say so.
    record = StateStore(config.state_file).get_all_records()["vis0:1b"]
    assert record is not None and record.link_mode is LinkMode.COPY
    lms.refused = set()
    assert statuses(run(syncer, config, LinkMode.COPY)) == {"vis0": "synced"}


def test_repull_onto_a_file_studiolink_did_not_make_is_refused(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    run(syncer, config)
    add_bundle(config, "vis0", 0, generation=1)
    (model,) = scan(config)
    name = model.artifact_import_filename(model.artifacts[0])
    target = destination_path(config.lmstudio_models_dir, model.import_user_repo, name)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"someone else's file")

    results = run(syncer, config)

    assert statuses(results) == {"vis0": "error"}
    assert "not verified" in results[0].message
    assert target.read_bytes() == b"someone else's file"


def test_adopting_a_bundle_before_a_deletion_lists_again(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    add_bundle(config, "vis1", 1, generation=1)
    lms.refused = {repo_of(config, "vis1")}
    assert statuses(run(syncer, config))["vis1"] == "error"
    lms.refused = set()
    lms.ls_calls = 0

    # vis0 lists once; vis1's new files are already in place, but its
    # confirmation leads to deleting the previous bundle, so it lists again.
    assert statuses(run(syncer, config)) == {"vis0": "skipped", "vis1": "synced"}
    assert lms.ls_calls == 2


def test_repair_forces_a_new_inventory(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    record = StateStore(config.state_file).get_all_records().get("vis1:1b")
    assert record is not None
    projector = record.artifacts[1].imported_model_path
    assert projector is not None
    projector.unlink()
    lms.ls_calls = 0

    results = statuses(run(syncer, config))

    assert results == {"vis0": "skipped", "vis1": "synced"}
    assert projector.is_file()
    assert lms.ls_calls == 2


def test_repull_of_bundle_lists_again_for_the_next_one(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    add_bundle(config, "vis0", 0, generation=1)
    lms.ls_calls = 0

    # vis0 lists after its import; its reclaim deletes files, so vis1 lists
    # again instead of trusting the inventory from before the deletion.
    assert statuses(run(syncer, config)) == {"vis0": "synced", "vis1": "skipped"}
    assert lms.ls_calls == 2


def test_link_mode_conversion_forces_a_new_inventory(env):
    config, lms, syncer, _ = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    lms.lag = 1  # Replaced files are new to LM Studio too.
    lms.ls_calls = 0

    results = run(syncer, config, LinkMode.COPY)

    assert set(statuses(results).values()) == {"synced"}
    assert lms.confirmed >= 3
    assert lms.ls_calls == 6  # Each converted bundle: one miss, one hit.
    for result in results:
        assert result.record is not None
        assert result.record.link_mode is LinkMode.COPY
        assert result.record.vision_confirmed


def test_rebuilt_state_in_another_mode_forces_a_new_inventory(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    # Lost state: each bundle is rebuilt in place from its verified import, so
    # there is no previous record and no reclaim, only replaced files.
    config.state_file.unlink()
    lms.lag = 1
    lms.ls_calls = lms.confirmed = 0
    sleeps.clear()

    results = run(syncer, config, LinkMode.COPY)

    assert set(statuses(results).values()) == {"synced"}
    assert lms.confirmed == 3
    assert lms.ls_calls == 6  # Each rebuilt bundle: one miss, one hit.
    assert len(sleeps) == 3


def after_model(monkeypatch, name: str, action) -> None:
    """Run action once, the first time a sync has finished with `name`."""
    sync_one = Syncer._sync_one
    pending = [action]

    def wrapped(self, model, *args, **kwargs):
        result = sync_one(self, model, *args, **kwargs)
        if model.repository == name and pending:
            pending.pop()()
        return result

    monkeypatch.setattr(Syncer, "_sync_one", wrapped)


def test_reverified_bundle_lists_for_itself(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    store = StateStore(config.state_file)
    records = store.get_all_records()
    records["vis1:1b"] = replace(records["vis1:1b"], vision_confirmed=False)
    store.save(records)
    lms.ls_calls = 0

    # vis1's files are unchanged, but its check can end in a reclaim, so it
    # does not reuse the inventory vis0 fetched.
    assert statuses(run(syncer, config)) == {"vis0": "skipped", "vis1": "synced"}
    assert lms.ls_calls == 2


def test_index_change_mid_sync_only_affects_status(env, monkeypatch):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    files = _snapshot(config.lmstudio_models_dir)
    state = config.state_file.read_bytes()
    # LM Studio stops pairing vis1 after vis0's listing; the shared inventory
    # reports it on the next sync.
    after_model(monkeypatch, "vis0", lambda: lms.refused_names.add("vis1"))

    assert statuses(run(syncer, config)) == {"vis0": "skipped", "vis1": "skipped"}
    assert _snapshot(config.lmstudio_models_dir) == files
    assert config.state_file.read_bytes() == state

    assert statuses(run(syncer, config)) == {"vis0": "skipped", "vis1": "error"}
    assert _snapshot(config.lmstudio_models_dir) == files


def test_file_change_mid_sync_is_checked_afresh(env, monkeypatch):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    record = StateStore(config.state_file).get_all_records().get("vis1:1b")
    assert record is not None
    projector = record.artifacts[1].imported_model_path
    assert projector is not None
    after_model(monkeypatch, "vis0", projector.unlink)
    lms.ls_calls = 0

    # vis1 is no longer synced, so it is repaired and listed after the repair.
    assert statuses(run(syncer, config)) == {"vis0": "skipped", "vis1": "synced"}
    assert projector.is_file()
    assert lms.ls_calls == 2


def test_plain_import_between_bundles_forces_a_new_inventory(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis2", 2)
    run(syncer, config)
    add_plain(config, "vis1", 1)  # Scanned between the two bundles.
    lms.ls_calls = 0

    results = run(syncer, config)

    assert [r.model.repository for r in results] == ["vis0", "vis1", "vis2"]
    assert statuses(results) == {"vis0": "skipped", "vis1": "synced", "vis2": "skipped"}
    assert lms.ls_calls == 2


def test_unchanged_bundle_indexed_after_the_shared_wait(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    run(syncer, config)
    files = _snapshot(config.lmstudio_models_dir)
    lms.refused_names = {"vis0"}
    # LM Studio re-indexes vis1 and lists it again only after vis0's wait.
    model = next(
        item.path for item in lms.list_models() if "/vis1--bundle-" in item.path
    )
    for key in [key for key in lms._seen if key[0] == model]:
        lms._seen[key] = lms._clock + INVENTORY_ATTEMPTS + 2

    # The shared wait is over, so vis1 is reported unconfirmed, and nothing
    # is deleted.
    assert statuses(run(syncer, config)) == {"vis0": "error", "vis1": "error"}
    record = StateStore(config.state_file).get_all_records().get("vis1:1b")
    assert record is not None and not record.vision_confirmed
    assert _snapshot(config.lmstudio_models_dir) == files

    # The next sync re-verifies both, each with its own listing.
    lms.refused_names = set()
    assert statuses(run(syncer, config)) == {"vis0": "synced", "vis1": "synced"}
    record = StateStore(config.state_file).get_all_records().get("vis1:1b")
    assert record is not None and record.vision_confirmed
    assert _snapshot(config.lmstudio_models_dir) == files


def test_single_fresh_bundle_is_saved_unconfirmed_then_confirmed(env, monkeypatch):
    config, lms, syncer, sleeps = env
    add_plain(config, "plain", 0)
    add_bundle(config, "vis0", 0)  # Scanned last: its import is the last change.
    lms.lag = 2
    saves = []
    monkeypatch.setattr(syncer.state, "save", _recording(syncer.state, saves))

    assert statuses(run(syncer, config)) == {"plain": "synced", "vis0": "synced"}
    assert (lms.ls_calls, len(sleeps)) == (3, 2)
    plain = {"plain:1b": True}
    assert saves == [plain, plain | {"vis0:1b": False}, plain | {"vis0:1b": True}]


def _recording(store, saves):
    save = store.save

    def recording(records):
        saves.append({name: r.vision_confirmed for name, r in records.items()})
        return save(records)

    return recording


def test_new_bundles_wait_unconfirmed_and_a_rerun_finishes(env, monkeypatch):
    config, lms, syncer, _ = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    add_plain(config, "plain", 0)

    def interrupted(self, pending, records):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Syncer, "_confirm_pending", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run(syncer, config)
    records = StateStore(config.state_file).get_all_records()
    assert len(records) == 4
    assert [r.vision_confirmed for name, r in sorted(records.items())] == [
        True,
        False,
        False,
        False,
    ]
    files = _snapshot(config.lmstudio_models_dir)
    imports = len(lms.calls)
    lms.ls_calls = 0

    # The unconfirmed records are re-verified on the import path, each with
    # its own listing, and nothing is imported again or deleted.
    results = statuses(run(syncer, config))

    assert results == {"plain": "skipped", **{f"vis{i}": "synced" for i in range(3)}}
    assert len(lms.calls) == imports
    assert lms.ls_calls == 3
    assert _snapshot(config.lmstudio_models_dir) == files
    records = StateStore(config.state_file).get_all_records()
    assert all(record.vision_confirmed for record in records.values())


def test_changed_file_of_a_pending_bundle_is_not_reported_synced(env, monkeypatch):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_plain(config, "vis1", 1)
    root = config.lmstudio_models_dir

    def replace_projector():
        (projector,) = root.rglob("mmproj-*.gguf")
        projector.unlink()
        projector.write_bytes(b"someone else's file")

    after_model(monkeypatch, "vis0", replace_projector)

    results = run(syncer, config)

    assert statuses(results) == {"vis0": "error", "vis1": "synced"}
    assert "changed before LM Studio confirmed" in results[0].message
    record = StateStore(config.state_file).get_all_records().get("vis0:1b")
    assert record is not None and not record.vision_confirmed
    # The next sync will not overwrite a file it did not create.
    results = run(syncer, config)
    assert statuses(results) == {"vis0": "error", "vis1": "skipped"}
    assert "not verified" in results[0].message
    assert next(root.rglob("mmproj-*.gguf")).read_bytes() == b"someone else's file"


def test_removed_projector_of_a_pending_bundle_is_not_reported_synced(env, monkeypatch):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    root = config.lmstudio_models_dir
    after_model(monkeypatch, "vis0", lambda: next(root.rglob("mmproj-*.gguf")).unlink())

    assert statuses(run(syncer, config)) == {"vis0": "error"}
    assert statuses(run(syncer, config)) == {"vis0": "synced"}


def test_fresh_bundles_failing_inventory_and_refusal(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    lms.fail = True

    results = run(syncer, config)

    assert all("inventory unavailable" in result.message for result in results)
    assert lms.ls_calls == 3  # One try per bundle.
    records = StateStore(config.state_file).get_all_records()
    assert len(records) == 3
    assert not any(record.vision_confirmed for record in records.values())

    config.state_file.unlink()
    lms.fail, lms.ls_calls = False, 0
    lms.refused_names = {"vis0", "vis1", "vis2"}
    results = run(syncer, config)

    assert all("vision-capable" in result.message for result in results)
    assert lms.ls_calls == INVENTORY_ATTEMPTS
    assert len(sleeps) == INVENTORY_ATTEMPTS - 1
    records = StateStore(config.state_file).get_all_records()
    assert len(records) == 3
    assert not any(record.vision_confirmed for record in records.values())


def test_copied_bundle_is_confirmed_before_the_next_copy(env, monkeypatch):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    add_bundle(config, "vis1", 1)
    seen = []
    after_model(
        monkeypatch,
        "vis1",
        lambda: seen.append(
            StateStore(config.state_file)
            .get_all_records()
            .get("vis0:1b")
            .vision_confirmed
        ),
    )

    assert statuses(run(syncer, config, LinkMode.COPY)) == {
        "vis0": "synced",
        "vis1": "synced",
    }
    assert seen == [True]
    assert lms.ls_calls == 2


def test_model_named_twice_is_checked_in_its_own_turn(env):
    config, lms, syncer, _ = env
    add_bundle(config, "vis0", 0)
    (model,) = scan(config)

    results = syncer.sync([model, model], LinkMode.HARD_LINK, ImportMode.ALIAS, False)

    assert [r.status for r in results] == ["synced", "skipped"]
    assert lms.ls_calls == 1


def test_new_bundle_among_unchanged_ones_lists_once(env):
    config, lms, syncer, sleeps = env
    add_bundle(config, "vis1", 1)
    add_bundle(config, "vis2", 2)
    run(syncer, config)
    add_bundle(config, "vis0", 0)  # Scanned first, checked last.
    lms.ls_calls = 0

    results = statuses(run(syncer, config))

    assert results == {"vis0": "synced", "vis1": "skipped", "vis2": "skipped"}
    # The listing vis1 fetched after vis0's import also answers vis0.
    assert lms.ls_calls == 1
    assert sleeps == []
