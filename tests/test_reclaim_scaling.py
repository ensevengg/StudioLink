"""Re-pull reclaim: the faster link walk and keep set protect exactly as before."""

from __future__ import annotations

import hashlib
import os
import pathlib
import stat
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeLMStudio, write_blob, write_manifest

import studiolink.files as files_module
import studiolink.syncer as syncer_module
from studiolink.files import SymlinkReferences, _is_link, link_target
from studiolink.models import ArtifactRole, LinkMode
from studiolink.service import StudioLinkService
from studiolink.syncer import Syncer

needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="the tree is built with POSIX symlinks"
)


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


@needs_symlinks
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

    def is_junction(self):
        return same(self, junctions) or real_is_junction(self)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "readlink", readlink)
    monkeypatch.setattr(os, "lstat", lstat)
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
    assert sorted(walked.errors) == sorted(expected_errors)
    if faults == "none":
        assert expected_errors == []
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


@needs_symlinks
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


def test_walk_of_a_missing_root_is_an_error(tmp_path):
    expected = reference_walk(tmp_path / "missing")
    walked = SymlinkReferences(tmp_path / "missing")
    assert (walked._targets, walked.errors) == expected
    assert len(walked.errors) == 1


@needs_symlinks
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
    def __init__(self, make_config, count: int, mode: LinkMode = LinkMode.COPY):
        self.config = make_config() if callable(make_config) else make_config
        self.adapter = FakeLMStudio()
        self.adapter.config = self.config
        self.service = StudioLinkService(config=self.config, lmstudio=self.adapter)
        self.count = count
        self.mode = mode
        self.pull(0)
        results = self.service.sync(sync_all=True, link_mode=mode)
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


@needs_symlinks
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


@needs_symlinks
def test_folder_link_made_mid_sync_still_maps_another_records_file(
    make_config, monkeypatch
):
    """A record is resolved fresh at every reclaim, never from an earlier one.

    ``other`` records its import through ``alias/`` beside the models folder
    (so the link walk never sees it), which only becomes a link to ``m1``'s
    folder after the first reclaim. From then on its file is
    ``m1``'s old file, which must stay. Its second file shares a name with
    ``m0``'s, so the first reclaim already looks at ``other``: a result kept
    from then would miss the link.
    """
    library = Library(make_config, 2)
    root = library.config.lmstudio_models_dir
    shared = library.destination(1)
    first = library.destination(0)
    records = library.service.state.get_all_records()
    alias = root.parent / "alias"
    template = records["m1:1b"]
    other = replace(
        template,
        canonical_name="other:1b",
        user_repo="someone/other",
        artifacts=(
            replace(template.artifacts[0], imported_model_path=alias / shared.name),
            replace(
                template.artifacts[0],
                role=ArtifactRole.PROJECTOR,
                imported_model_path=root / "elsewhere" / first.name,
            ),
        ),
    )
    records["other:1b"] = other
    library.service.state.save(records)
    assert library.service.state.get_all_records()["other:1b"] == other
    library.pull(1)
    real_reclaim = Syncer._reclaim
    reclaims = []

    def reclaim(self, existing, record, records):
        if reclaims:
            alias.symlink_to(shared.parent, target_is_directory=True)
        reclaims.append(existing.canonical_name)
        return real_reclaim(self, existing, record, records)

    monkeypatch.setattr(Syncer, "_reclaim", reclaim)
    results = library.service.sync(
        model_names=["m0:1b", "m1:1b"], link_mode=LinkMode.COPY
    )

    assert [result.status for result in results] == ["synced", "synced"]
    assert reclaims == ["m0:1b", "m1:1b"]
    assert not first.exists()
    assert shared.exists()


def test_record_with_unknown_file_name_is_always_resolved():
    record = replace_record_paths(Path("/x/a.gguf"), Path("/"))
    assert syncer_module._file_names(record) is None
    assert syncer_module._may_share(None, frozenset())
    assert syncer_module._file_names(replace_record_paths(Path("/x/A.gguf"), None))


def replace_record_paths(alias: Path, imported: Path | None):
    from datetime import datetime, timezone

    from studiolink.models import SyncedArtifact, SyncRecord

    return SyncRecord(
        canonical_name="x:1b",
        user_repo="ollama/x",
        link_mode=LinkMode.COPY,
        imported_at=datetime.now(tz=timezone.utc),
        artifacts=(
            SyncedArtifact(
                role=ArtifactRole.MODEL,
                digest="sha256:" + "a" * 64,
                blob_path=Path("/blob"),
                import_alias_path=alias,
                imported_model_path=imported,
            ),
        ),
    )


def reclaim_resolutions(make_config, monkeypatch, count: int) -> list[int]:
    """How many destination resolutions each reclaim makes, re-pulling all."""
    base = make_config()
    library = Library(
        replace(
            base,
            lmstudio_models_dir=base.lmstudio_models_dir.with_name(f"models-{count}"),
            state_file=base.state_file.with_name(f"state-{count}.json"),
            import_staging_dir=base.import_staging_dir.with_name(f"imports-{count}"),
        ),
        count,
    )
    library.pull(1)
    real_contained = files_module._contained
    real_reclaim = Syncer._reclaim
    counter = [0]
    per_reclaim: list[int] = []

    def contained(*args, **kwargs):
        counter[0] += 1
        return real_contained(*args, **kwargs)

    def reclaim(self, *args, **kwargs):
        before = counter[0]
        try:
            return real_reclaim(self, *args, **kwargs)
        finally:
            per_reclaim.append(counter[0] - before)

    with monkeypatch.context() as patch:
        patch.setattr(files_module, "_contained", contained)
        patch.setattr(Syncer, "_reclaim", reclaim)
        results = library.service.sync(sync_all=True, link_mode=LinkMode.COPY)
    assert [result.status for result in results] == ["synced"] * count
    assert len(per_reclaim) == count
    return per_reclaim


def test_reclaim_work_does_not_grow_with_the_library(make_config, monkeypatch):
    small = reclaim_resolutions(make_config, monkeypatch, 3)
    large = reclaim_resolutions(make_config, monkeypatch, 15)
    # Before: each reclaim resolved every other record (2 + 15 at the end).
    assert max(large) == max(small) == min(large)
