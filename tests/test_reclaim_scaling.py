"""The walk for users' links, and what re-pull reclaim spares because of it."""

from __future__ import annotations

import hashlib
import os
import pathlib
import stat
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from conftest import FakeLMStudio, write_blob, write_manifest

import studiolink.files as files_module
import studiolink.syncer as syncer_module
from studiolink.files import SymlinkReferences, _is_link, link_target
from studiolink.models import ArtifactRole, LinkMode, SyncedArtifact, SyncRecord
from studiolink.service import StudioLinkService
from studiolink.state import StateStore
from studiolink.syncer import Syncer


def reference_walk(root: Path) -> tuple[dict[Path, set[Path]], list[str]]:
    """The walk SymlinkReferences did before it used directory entry types."""
    references = SymlinkReferences.__new__(SymlinkReferences)
    references._keys = {}
    references.root = Path(os.path.normcase(os.path.realpath(root)))
    errors: list[str] = []
    targets: dict[Path, set[Path]] = {}

    def note(exc: OSError) -> None:
        errors.append(str(exc))

    for directory, dirs, files in os.walk(root, onerror=note):
        for name in (*dirs, *files):
            path = Path(directory) / name
            try:
                if _is_link(path):
                    target = references._key(link_target(path))
                    targets.setdefault(target, set()).add(path)
            except OSError as exc:
                note(exc)
        dirs[:] = [d for d in dirs if not Path(directory, d).is_junction()]
    return targets, errors


class UnknownTypeEntry:
    """A directory entry from a filesystem that reports DT_UNKNOWN.

    Mirrors CPython's fallback: every type question is an lstat (or a stat
    when following links), FileNotFoundError reads as False, other errors
    propagate.
    """

    def __init__(self, entry: os.DirEntry[str], junctions: set[str]) -> None:
        self.name = entry.name
        self.path = entry.path
        self._junctions = junctions

    def __fspath__(self) -> str:
        return self.path

    def _mode(self, follow: bool) -> int | None:
        try:
            return (os.stat if follow else os.lstat)(self.path).st_mode
        except FileNotFoundError:
            return None

    def is_symlink(self) -> bool:
        mode = self._mode(False)
        return mode is not None and stat.S_ISLNK(mode)

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        mode = self._mode(follow_symlinks)
        return mode is not None and stat.S_ISDIR(mode)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        mode = self._mode(follow_symlinks)
        return mode is not None and stat.S_ISREG(mode)

    def is_junction(self) -> bool:
        return self.path in self._junctions


class JunctionEntry:
    """A real directory entry, except that some folders report as junctions."""

    def __init__(self, entry: os.DirEntry[str], junctions: set[str]) -> None:
        self._entry = entry
        self.name = entry.name
        self.path = entry.path
        self._junctions = junctions

    def __fspath__(self) -> str:
        return self.path

    def is_symlink(self) -> bool:
        return self._entry.is_symlink()

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._entry.is_dir(follow_symlinks=follow_symlinks)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._entry.is_file(follow_symlinks=follow_symlinks)

    def is_junction(self) -> bool:
        return self.path in self._junctions


class Listing:
    """os.scandir's context manager over a fixed, possibly failing, listing."""

    def __init__(self, entries, fail_after: int | None = None) -> None:
        self._entries = list(entries)
        self._fail_after = fail_after
        self._index = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def close(self) -> None:
        return None

    def __iter__(self):
        return self

    def __next__(self):
        # os.walk calls next() itself on older Pythons.
        if self._index == self._fail_after:
            raise OSError(5, "Input/output error", "mid-listing")
        if self._index >= len(self._entries):
            raise StopIteration
        self._index += 1
        return self._entries[self._index - 1]


def build_tree(base: Path, *, symlinked_root: bool) -> tuple[Path, dict]:
    """A library with every kind of entry the walk must classify."""
    outside = base / "outside"
    (outside / "folder").mkdir(parents=True)
    (outside / "weights.gguf").write_bytes(b"w")
    # A link inside a symlinked folder must not be found: it is never entered.
    (outside / "folder" / "hidden.link").symlink_to(outside / "weights.gguf")
    real_root = base / "real-models"
    real_root.mkdir()
    if symlinked_root:
        root = base / "models"
        root.symlink_to(real_root, target_is_directory=True)
    else:
        root = real_root
    repo = real_root / "ollama" / "llama3"
    repo.mkdir(parents=True)
    model = repo / "llama3-1b.gguf"
    model.write_bytes(b"m")
    (real_root / "mine").mkdir()
    (real_root / "mine" / "deep" / "deeper").mkdir(parents=True)
    (real_root / "mine" / "file.link").symlink_to(model)
    (real_root / "mine" / "relative.link").symlink_to(
        Path("..") / "ollama" / "llama3" / "llama3-1b.gguf"
    )
    (real_root / "mine" / "deep" / "deeper" / "dir.link").symlink_to(
        repo, target_is_directory=True
    )
    (real_root / "mine" / "outside.link").symlink_to(
        outside / "folder", target_is_directory=True
    )
    (real_root / "mine" / "dangling.link").symlink_to(real_root / "gone.gguf")
    (real_root / "mine" / "chain.link").symlink_to(real_root / "mine" / "file.link")
    (real_root / "mine" / "plain.gguf").write_bytes(b"p")
    # Pretends to be a junction: a real folder holding a link that must stay
    # unseen, because junctions are recorded and never entered.
    junction = real_root / "junction"
    junction.mkdir()
    (junction / "inside.link").symlink_to(model)
    locked = real_root / "mine" / "locked"
    locked.mkdir()
    (locked / "secret.link").symlink_to(model)
    torn = real_root / "torn"
    torn.mkdir()
    for index in range(4):
        (torn / f"t{index}.link").symlink_to(model)
    vanishing = real_root / "vanishing"
    vanishing.mkdir()
    (vanishing / "gone.link").symlink_to(model)
    (vanishing / "gone-dir").mkdir()
    (vanishing / "stays.link").symlink_to(model)
    return root, {
        "junction": junction,
        "junction_target": repo,
        "locked": locked,
        "torn": torn,
        "vanishing": vanishing,
        "unreadable_entry": real_root / "mine" / "deep" / "deeper" / "dir.link",
    }


@pytest.mark.parametrize("symlinked_root", [False, True], ids=["root", "linked-root"])
@pytest.mark.parametrize("entry_types", ["native", "unknown"])
@pytest.mark.parametrize(
    "faults", ["none", "locked", "torn", "vanishing", "lstat-denied", "all"]
)
def test_walk_matches_the_per_path_walk(
    tmp_path, monkeypatch, symlinked_root, entry_types, faults
):
    root, special = build_tree(tmp_path, symlinked_root=symlinked_root)
    real_root = Path(os.path.realpath(root))
    junction = os.fspath(special["junction"])
    # The walk sees paths spelled through the configured root.
    junctions = {junction, os.path.join(os.fspath(root), "junction")}
    real_scandir = os.scandir
    real_readlink = os.readlink
    real_lstat = os.lstat
    real_stat = os.stat
    real_is_junction = pathlib.Path.is_junction
    every = {"locked", "torn", "vanishing", "lstat-denied"}
    active = every if faults == "all" else {faults}
    denied = {
        os.fspath(special["unreadable_entry"]),
        os.path.join(os.fspath(root), "mine", "deep", "deeper", "dir.link"),
    }

    def same(path, candidates) -> bool:
        return os.fspath(path) in candidates

    def scandir(path="."):
        resolved = Path(os.path.realpath(path))
        if "locked" in active and resolved == special["locked"]:
            raise PermissionError(13, "Permission denied", os.fspath(path))
        with real_scandir(path) as listing:
            entries = sorted(listing, key=lambda entry: entry.name)
        if "vanishing" in active and resolved == special["vanishing"]:
            # Listed, then removed before anyone asks what they are.
            for entry in entries:
                if entry.name == "gone.link":
                    os.unlink(entry.path)
                elif entry.name == "gone-dir":
                    os.rmdir(entry.path)
        wrap = UnknownTypeEntry if entry_types == "unknown" else JunctionEntry
        wrapped = [wrap(entry, junctions) for entry in entries]
        fail_after = 2 if "torn" in active and resolved == special["torn"] else None
        return Listing(wrapped, fail_after)

    def readlink(path, *args, **kwargs):
        if "lstat-denied" in active and same(path, denied):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        if same(path, junctions):
            return os.fspath(special["junction_target"])
        return real_readlink(path, *args, **kwargs)

    def lstat(path, *args, **kwargs):
        if "lstat-denied" in active and same(path, denied):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    def stat_(path, *args, follow_symlinks=True, **kwargs):
        # Path.lstat() before 3.14 is os.stat(path, follow_symlinks=False).
        if not follow_symlinks:
            return lstat(path)
        return real_stat(path, *args, **kwargs)

    def is_junction(self):
        return same(self, junctions) or real_is_junction(self)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "readlink", readlink)
    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "stat", stat_)
    monkeypatch.setattr(pathlib.Path, "is_junction", is_junction)

    def snapshot():
        # The vanishing folder is emptied by each walk; rebuild it first.
        vanishing = special["vanishing"]
        if not (vanishing / "gone.link").is_symlink():
            model = real_root / "ollama" / "llama3" / "llama3-1b.gguf"
            (vanishing / "gone.link").symlink_to(model)
        (vanishing / "gone-dir").mkdir(exist_ok=True)

    snapshot()
    expected_targets, expected_errors = reference_walk(root)
    snapshot()
    walked = SymlinkReferences(root)

    assert walked._targets == expected_targets
    # The listed type may also notice what lstat would have passed over.
    assert set(expected_errors) <= set(walked.errors)
    if faults == "none":
        assert walked.errors == expected_errors == []
    # The tree really exercises each case.
    found = {link.name for links in walked._targets.values() for link in links}
    assert {"file.link", "relative.link", "outside.link"} <= found
    assert ("dir.link" in found) is ("lstat-denied" not in active)
    assert {"dangling.link", "chain.link", "junction"} <= found
    assert "hidden.link" not in found and "inside.link" not in found
    if "locked" in active:
        assert "secret.link" not in found
        assert any("Permission denied" in error for error in walked.errors)
    else:
        assert "secret.link" in found
    if "torn" in active:
        assert not any(name.startswith("t") and name[1].isdigit() for name in found)
    if "vanishing" in active:
        assert "gone.link" not in found and "stays.link" in found


def test_walk_reports_a_link_whose_target_cannot_be_read(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    (root / "a.link").symlink_to(tmp_path / "x")
    real_readlink = os.readlink

    def readlink(path, *args, **kwargs):
        if Path(path).name == "a.link":
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_readlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "readlink", readlink)
    walked = SymlinkReferences(root)
    assert walked._targets == {}
    assert len(walked.errors) == 1 and "Permission denied" in walked.errors[0]


def test_walk_reports_an_entry_whose_type_cannot_be_read(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    for name in ("a.gguf", "b.gguf"):
        (root / name).write_bytes(b"m")
    real_scandir = os.scandir

    class Unreadable(UnknownTypeEntry):
        def is_symlink(self) -> bool:
            raise PermissionError(13, "Permission denied", self.path)

    def scandir(path="."):
        with real_scandir(path) as listing:
            first, last = sorted(listing, key=lambda entry: entry.name)
        return Listing([Unreadable(first, set()), last])

    monkeypatch.setattr(os, "scandir", scandir)
    walked = SymlinkReferences(root)
    assert len(walked.errors) == 1 and "a.gguf" in walked.errors[0]


def test_walk_of_a_missing_root_is_an_error(tmp_path):
    expected = reference_walk(tmp_path / "missing")
    walked = SymlinkReferences(tmp_path / "missing")
    assert (walked._targets, walked.errors) == expected
    assert len(walked.errors) == 1


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs POSIX permissions that apply to this user",
)
def test_folder_that_can_be_listed_but_not_entered(tmp_path):
    root = tmp_path / "models"
    shut = root / "someone" / "shut"
    shut.mkdir(parents=True)
    (shut / "model.gguf").write_bytes(b"m")
    shut.chmod(0o444)
    try:
        walked = SymlinkReferences(root)
    finally:
        shut.chmod(0o755)
    assert len(walked.errors) == 1 and "Permission denied" in walked.errors[0]


def test_protects_ignores_removed_links_and_skips_unrelated_paths(tmp_path):
    root = tmp_path / "models"
    (root / "repo").mkdir(parents=True)
    model = root / "repo" / "m.gguf"
    model.write_bytes(b"m")
    link = root / "mine.link"
    link.symlink_to(model)
    references = SymlinkReferences(root)

    class Exploding(set):
        def __iter__(self):
            raise AssertionError("removed paths read without any link involved")

    assert not references.protects(root / "repo" / "other.gguf", removed=Exploding())
    assert references.protects(model)
    assert not references.protects(model, removed={link})


def digest(index: int, generation: int) -> str:
    return "sha256:" + hashlib.sha256(f"{index}-{generation}".encode()).hexdigest()


class Library:
    def __init__(self, make_config, count: int):
        self.config = make_config()
        self.service = StudioLinkService(
            config=self.config, lmstudio=FakeLMStudio(self.config)
        )
        self.count = count
        self.pull(0)
        results = self.service.sync(sync_all=True, link_mode=LinkMode.COPY)
        assert all(result.status == "synced" for result in results), results

    def pull(self, generation: int, indexes=None) -> None:
        for index in range(self.count) if indexes is None else indexes:
            write_manifest(
                self.config, repository=f"m{index}", digest=digest(index, generation)
            )
            write_blob(self.config, digest(index, generation))

    def destination(self, index: int) -> Path:
        record = self.service.state.get_all_records()[f"m{index}:1b"]
        return files_module.artifact_destination(
            record, record.artifacts[0], self.config.lmstudio_models_dir
        )


def test_link_made_between_two_reclaims_is_honoured(make_config, monkeypatch):
    library = Library(make_config, 3)
    first, second = library.destination(0), library.destination(1)
    library.pull(1)
    real_remove = syncer_module.remove_import
    calls = []
    mine = library.config.lmstudio_models_dir / "mine.link"

    def remove_import(record, *args, **kwargs):
        real_remove(record, *args, **kwargs)
        calls.append(record.canonical_name)
        if len(calls) == 1:
            # The user links the next model's old file while sync runs.
            mine.symlink_to(second)

    monkeypatch.setattr(syncer_module, "remove_import", remove_import)
    results = library.service.sync(sync_all=True, link_mode=LinkMode.COPY)

    assert [result.status for result in results] == ["synced"] * 3
    assert calls == ["m0:1b", "m1:1b", "m2:1b"]
    assert not first.exists()
    assert second.exists() and mine.resolve() == second.resolve()


def test_reclaim_keeps_files_another_model_still_uses(make_config, monkeypatch):
    config = make_config()
    syncer = Syncer(config, FakeLMStudio(config), StateStore(config.state_file))
    now = datetime.now(tz=timezone.utc)

    def record(name: str, filename: str) -> SyncRecord:
        dest = config.lmstudio_models_dir / "ollama" / "shared" / filename
        alias = config.import_staging_dir / filename
        for path in (dest, alias):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(filename.encode())
        artifact = SyncedArtifact(
            role=ArtifactRole.MODEL,
            digest=digest(0, 0),
            blob_path=alias,
            import_alias_path=alias,
            imported_model_path=dest,
            imported_identity=files_module.identity(dest),
        )
        return SyncRecord(name, "ollama/shared", LinkMode.COPY, now, (artifact,))

    old, new = record("m:1b", "old.gguf"), record("m:1b", "new.gguf")
    other = replace(old, canonical_name="o:1b")
    (artifact,) = old.artifacts
    used = [artifact.imported_model_path, artifact.import_alias_path]

    # Another record keeps them, a 0.2.0 one without identity too.
    legacy_other = replace(
        other, artifacts=(replace(artifact, imported_identity=None),)
    )
    for others in ({"o:1b": other}, {"o:1b": legacy_other}):
        syncer._reclaim(old, new, {"m:1b": old, **others})
        assert all(path.exists() for path in used)

    def unreadable(path="."):
        raise PermissionError(13, "Permission denied", os.fspath(path))

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", unreadable)
        syncer._reclaim(old, new, {"m:1b": old})  # Links unknown: keeps all.
    assert all(path.exists() for path in used)
    syncer._reclaim(old, new, {"m:1b": old})
    assert not any(path.exists() for path in used)

    # A 0.2.0 record has no identity: an equal copy is still recognised.
    legacy = record("m:1b", "legacy.gguf")
    (artifact,) = legacy.artifacts
    legacy = replace(legacy, artifacts=(replace(artifact, imported_identity=None),))
    syncer._reclaim(legacy, new, {})
    assert not artifact.imported_model_path.exists()
    # An import the user already deleted is nothing to refuse.
    artifact.import_alias_path.write_bytes(b"alias")
    syncer._reclaim(legacy, new, {})
    assert not artifact.import_alias_path.exists()
