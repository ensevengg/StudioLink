"""One `lms ls` inventory per sync, shared by vision bundles until files change."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from conftest import FakeLMStudio, write_blob, write_manifest

import studiolink.syncer as syncer_module
from studiolink.lmstudio_adapter import LMStudioError
from studiolink.models import ImportMode, LinkMode, LMStudioModel
from studiolink.ollama_adapter import OllamaAdapter
from studiolink.state import StateStore
from studiolink.syncer import INVENTORY_ATTEMPTS, Syncer

MODEL_TYPE = "application/vnd.ollama.image.model"
PROJECTOR_TYPE = "application/vnd.ollama.image.projector"


def _digest(char: str, index: int, generation: int = 0) -> str:
    return "sha256:" + f"{char}{generation:02d}{index:04d}".ljust(64, char)


def add_bundle(config, name: str, index: int, generation: int = 0) -> None:
    model, projector = _digest("a", index, generation), _digest("b", index, generation)
    write_manifest(
        config,
        repository=name,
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
    return OllamaAdapter(config).scan_models()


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
        self.refused: set[str] = set()
        self.lag = 0
        self.fail = False
        self.ls_calls = 0
        self._clock = 0  # Like ls_calls, but never reset by tests.
        self._seen: dict[tuple[str, int], int] = {}
        self._snapshots: dict[int, tuple[tuple, dict]] = {}
        self.confirmed = 0
        self.stale: list[str] = []

    def list_models(self) -> tuple[LMStudioModel, ...]:
        self.ls_calls += 1
        self._clock += 1
        if self.fail:
            raise LMStudioError("inventory unavailable", ["lms"], 1, "boom")
        root = self.config.lmstudio_models_dir
        snapshot = _snapshot(root) if root.exists() else {}
        visible = []
        for item in super().list_models():
            path = root / item.path
            key = (item.path, os.lstat(path).st_ino)
            first = self._seen.setdefault(key, self._clock)
            if self._clock - first < self.lag:
                continue  # Not indexed yet.
            refused = any(item.path.startswith(repo + "/") for repo in self.refused)
            visible.append(
                LMStudioModel(
                    model_key=item.model_key,
                    path=item.path,
                    vision=item.vision and not refused,
                    model_type=item.model_type,
                )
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


def test_fresh_bundles_each_get_an_inventory_after_their_import(env):
    config, lms, syncer, _ = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"synced"}
    assert lms.ls_calls == 3
    assert lms.confirmed == 3


def test_refused_bundles_share_one_retry_budget(env):
    config, lms, syncer, sleeps = env
    for index in range(4):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    lms.refused = {repo_of(config, f"vis{index}") for index in range(4)}
    lms.ls_calls = 0
    sleeps.clear()

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"error"}
    assert all("vision-capable" in result.message for result in results)
    assert lms.ls_calls == INVENTORY_ATTEMPTS
    assert len(sleeps) == INVENTORY_ATTEMPTS - 1


@pytest.mark.parametrize("refused", [(0,), (1,), (2,), (0, 2), (0, 1, 2)])
def test_mixed_refused_and_good_bundles_in_any_order(env, refused):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    lms.refused = {repo_of(config, f"vis{index}") for index in refused}
    lms.ls_calls = 0
    sleeps.clear()

    results = statuses(run(syncer, config))

    assert results == {
        f"vis{index}": "error" if index in refused else "skipped" for index in range(3)
    }
    assert lms.ls_calls == INVENTORY_ATTEMPTS
    assert len(sleeps) == INVENTORY_ATTEMPTS - 1


def test_bundle_indexed_late_is_confirmed(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    lms.lag = 3

    results = run(syncer, config)

    assert set(statuses(results).values()) == {"synced"}
    # Each import starts a new inventory and a new budget, so every bundle
    # waits out the lag on its own: 4 listings, 3 sleeps each.
    assert lms.ls_calls == 12
    assert len(sleeps) == 9


def test_inventory_failure_is_not_cached(env):
    config, lms, syncer, sleeps = env
    for index in range(3):
        add_bundle(config, f"vis{index}", index)
    run(syncer, config)
    lms.fail = True
    lms.ls_calls = 0

    results = run(syncer, config)

    assert all("inventory unavailable" in result.message for result in results)
    assert lms.ls_calls == 3  # One try per bundle, as before.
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
    previous = StateStore(config.state_file).get_record("vis0:1b")
    assert previous is not None
    add_bundle(config, "vis0", 0, generation=1)
    add_bundle(config, "vis1", 1, generation=1)
    lms.refused = {repo_of(config, "vis0")}

    results = statuses(run(syncer, config))

    assert results == {"vis0": "error", "vis1": "synced"}
    assert StateStore(config.state_file).get_record("vis0:1b") == previous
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
    record = StateStore(config.state_file).get_record("vis1:1b")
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
