"""Re-pull reclaim: the faster link walk and keep set protect exactly as before."""

from __future__ import annotations

import hashlib
import os
import pathlib
import random
import shutil
import stat
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeLMStudio, write_blob, write_manifest

import studiolink.files as files_module
import studiolink.syncer as syncer_module
from studiolink.files import SymlinkReferences, _is_link, link_target
from studiolink.models import ArtifactRole, LinkMode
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
    if sys.version_info < (3, 14):
        assert sorted(walked.errors) == sorted(expected_errors)
    else:
        # The listed type may also notice what lstat would have passed over.
        assert Counter(expected_errors) <= Counter(walked.errors)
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
        _, expected = reference_walk(root)
    finally:
        shut.chmod(0o755)
    # Before 3.14 the lstat of each entry fails and keeps every old import,
    # as on main; 3.14's is_symlink() already reads that as "not a link".
    assert bool(walked.errors) is (sys.version_info < (3, 14))
    assert len(walked.errors) == len(expected)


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


def test_unrelated_record_escaping_the_root_still_keeps_old_imports(
    make_config, tmp_path
):
    """As on main: a record that cannot be resolved stops every reclaim."""
    library = Library(make_config, 2)
    root = library.config.lmstudio_models_dir
    old = library.destination(0)
    records = library.service.state.get_all_records()
    template = records["m1:1b"]
    records["evil:1b"] = replace(
        template,
        canonical_name="evil:1b",
        user_repo="someone/evil",
        artifacts=(replace(template.artifacts[0], imported_model_path=None),),
    )
    library.service.state.save(records)
    (tmp_path / "elsewhere").mkdir()
    (root / "someone").mkdir()
    make_link(root / "someone" / "evil", tmp_path / "elsewhere", folder=True)
    library.pull(1, indexes=[0])

    [result] = library.service.sync(model_names=["m0:1b"], link_mode=LinkMode.COPY)

    assert result.status == "error"
    assert "outside the configured models directory" in result.message
    assert old.exists()


def test_unusually_spelled_records_are_always_resolved(tmp_path):
    record = replace_record_paths(Path("/x/a.gguf"), Path("/"))
    assert syncer_module._file_names(record) is None
    assert syncer_module._file_names(replace_record_paths(Path("/x/A.gguf"), None))
    root = tmp_path / "models"
    plain = replace_record_paths(Path("/x/a.gguf"), root / "ollama" / "x" / "a.gguf")
    assert syncer_module._folder_depth(plain, root) == 2
    for spelled in (
        root / "ollama" / "CON" / "a.gguf",  # \\.\CON on Windows
        root / "ollama" / ".." / ".." / "a.gguf",
        tmp_path / "elsewhere" / "a.gguf",
    ):
        unusual = replace_record_paths(Path("/x/a.gguf"), spelled)
        assert syncer_module._folder_depth(unusual, root) is None
    assert syncer_module._folder_depth(replace(plain, user_repo="a/b/c"), root) is None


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


class MainReferences:
    """SymlinkReferences as on main: os.walk and an lstat per entry."""

    _key = SymlinkReferences._key

    def __init__(self, root: Path) -> None:
        self._keys: dict[Path, Path] = {}
        self.root = Path(os.path.normcase(os.path.realpath(root)))
        self._targets, self.errors = reference_walk(root)

    def protects(self, path: Path, *, removed=()) -> bool:
        gone = {self._key(p) for p in removed}
        key = self._key(path)
        candidates = [key]
        candidates.extend(
            parent
            for parent in key.parents
            if parent != self.root and parent.is_relative_to(self.root)
        )
        return any(
            self._key(link) not in gone and _is_link(link)
            for candidate in candidates
            for link in self._targets.get(candidate, ())
        )


def main_reclaim(syncer: Syncer, existing, record, records) -> None:
    """Syncer._reclaim and files.remove_import as on main."""
    root = syncer.config.lmstudio_models_dir
    staging = syncer.config.import_staging_dir
    keep = syncer._targets(record)
    keep.update(artifact.import_alias_path for artifact in record.artifacts)
    for name, other in records.items():
        if name != record.canonical_name:
            keep.update(syncer._targets(other))
            keep.update(artifact.import_alias_path for artifact in other.artifacts)
    references = MainReferences(root)
    if references.errors:
        return
    removed: set[Path] = set()
    for artifact in existing.artifacts:
        path = files_module.artifact_destination(existing, artifact, root)
        if path not in keep and (path.exists() or path.is_symlink()):
            if not files_module.owns_destination(existing, artifact, path):
                raise RuntimeError(f"Refusing to remove {path}")
            if references.protects(path, removed=removed):
                continue
            path.unlink()
            removed.add(path)
            files_module.remove_empty_parents(path, root)
    for artifact in existing.artifacts:
        alias = artifact.import_alias_path
        if alias.parent.resolve() == staging.resolve() and alias not in keep:
            if not references.protects(alias, removed=removed):
                alias.unlink(missing_ok=True)


def make_link(link: Path, target: Path, *, folder: bool = False) -> None:
    if folder and sys.platform == "win32" and len(link.name) % 2:
        import _winapi  # type: ignore[import-not-found]

        # Junctions need no privilege on Windows and are links here too.
        _winapi.CreateJunction(str(target), str(link))  # type: ignore[attr-defined]
        return
    try:
        link.symlink_to(target, target_is_directory=folder)
    except FileExistsError:
        raise
    except OSError as exc:  # pragma: no cover - Windows without Developer Mode
        pytest.skip(f"symlinks unavailable: {exc}")


def scenario(base: Path, template, seed: int):
    """A random library, re-pull plan and mid-sync changes, built under ``base``.

    Built twice from one seed, so main's logic and the new one each get an
    identical copy.
    """
    from datetime import datetime, timezone

    from studiolink.models import SyncedArtifact, SyncRecord

    rng = random.Random(seed)
    real = base / "real-models"
    real.mkdir(parents=True)
    root = real
    if rng.random() < 0.3:
        root = base / "models"
        make_link(root, real, folder=True)
    staging = base / "imports"
    staging.mkdir()
    outside = base / "outside"
    (outside / "x").mkdir(parents=True)
    config = replace(
        template,
        lmstudio_models_dir=root,
        import_staging_dir=staging,
        state_file=base / "state.json",
    )
    now = datetime.now(tz=timezone.utc)
    olds: list[Path] = []

    def record(name, repo, filename, *, spelled=None, imported=True, legacy=False):
        dest = root.joinpath(*repo.split("/"), filename)
        if imported:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(filename.encode())
        alias = staging / filename
        if not alias.exists():
            alias.write_bytes(filename.encode())
        artifact = SyncedArtifact(
            role=ArtifactRole.MODEL,
            digest="sha256:" + hashlib.sha256(filename.encode()).hexdigest(),
            blob_path=outside / "blob",
            import_alias_path=alias,
            imported_model_path=(spelled or dest) if imported else None,
            imported_identity=(
                None if legacy or not dest.exists() else files_module.identity(dest)
            ),
        )
        return SyncRecord(name, repo, LinkMode.COPY, now, (artifact,)), dest

    records = {}
    plan = []
    for index in range(rng.randint(2, 6)):
        name = f"m{index}:1b"
        repo = rng.choice([f"ollama/m{index}", "ollama/shared"])
        old_name = rng.choice([f"m{index}-old.gguf", "common.gguf"])
        spelled = None
        if rng.random() < 0.15:
            # Case differs from the disk: another path except on Windows.
            spelled = root.joinpath(*repo.upper().split("/"), old_name)
        old, dest = record(
            name, repo, old_name, spelled=spelled, legacy=rng.random() < 0.2
        )
        new_name = rng.choice([f"m{index}-new.gguf", f"m{index}-OLD.gguf"])
        new, _ = record(name, repo, new_name)
        records[name] = old
        plan.append((old, new))
        olds.append(dest)
    hooks: dict[int, list] = {}
    for index in range(rng.randint(0, 4)):
        kind = rng.choice(["shares", "via-alias", "escapes", "outside"] * 3 + ["bad"])
        name = f"o{index}:1b"
        target = rng.choice(olds)
        if kind == "shares":
            records[name], _ = record(name, "ollama/other", target.name)
            records[name] = replace(
                records[name],
                artifacts=(
                    replace(records[name].artifacts[0], imported_model_path=target),
                ),
            )
        elif kind == "via-alias":
            # Resolves to ``target`` once alias/ becomes a link mid-sync.
            alias = base / f"alias{index}"
            spelled = alias / target.name
            records[name], _ = record(name, "ollama/other", target.name)
            records[name] = replace(
                records[name],
                artifacts=(
                    replace(records[name].artifacts[0], imported_model_path=spelled),
                ),
            )
            hooks.setdefault(rng.randrange(len(plan)), []).append(
                lambda alias=alias, target=target: make_link(
                    alias, target.parent, folder=True
                )
            )
        elif kind == "bad":
            records[name], _ = record(name, "broken", "b.gguf", imported=False)
        elif kind == "escapes":
            # Unrelated, but its folder resolves outside the models directory.
            (root / "evil").mkdir(exist_ok=True)
            evil = root / "evil" / f"x{index}"
            records[name], _ = record(name, f"evil/x{index}", "e.gguf", imported=False)
            if rng.random() < 0.5:
                make_link(evil, outside / "x", folder=True)
            else:
                hooks.setdefault(rng.randrange(len(plan)), []).append(
                    lambda evil=evil: make_link(evil, outside / "x", folder=True)
                )
        else:
            records[name], _ = record(name, "ollama/far", "f.gguf")
            records[name] = replace(
                records[name],
                artifacts=(
                    replace(
                        records[name].artifacts[0],
                        imported_model_path=outside / "far" / "f.gguf",
                    ),
                ),
            )
    mine = real / "mine"
    mine.mkdir()
    for index in range(rng.randint(0, 3)):
        kind = rng.choice(["file", "folder", "dangling", "alias", "relative"])
        link = mine / f"l{index}"
        target = rng.choice(olds)
        if kind == "file":
            make_link(link, target)
        elif kind == "folder":
            make_link(link, target.parent, folder=True)
        elif kind == "dangling":
            make_link(link, real / "gone.gguf")
        elif kind == "alias":
            make_link(link, staging / target.name)
        else:
            make_link(link, Path(os.path.relpath(target, mine)))
    for index in range(rng.randint(0, 2)):
        # A user links an old file just before its reclaim.
        target = rng.choice(olds)
        link = mine / f"later{index}"
        hooks.setdefault(rng.randrange(len(plan)), []).append(
            lambda link=link, target=target: make_link(link, target)
        )
    denied = set()
    if rng.random() < 0.2:
        # Sorted relative names: both copies must pick the same folder.
        folders = {p.parent for p in olds} | {mine, root / "evil"}
        names = sorted(str(p.relative_to(base)) for p in folders if p.is_dir())
        denied.add(base / rng.choice(names))
    order = list(records.items())
    rng.shuffle(order)
    rng.shuffle(plan)
    return config, dict(order), plan, hooks, denied


def play(base, template, seed, reclaim, denied_all):
    config, records, plan, hooks, denied = scenario(base, template, seed)
    denied_all.update(os.path.realpath(path) for path in denied)
    syncer = Syncer(config, FakeLMStudio(), StateStore(config.state_file))
    before = set(base.rglob("*"))
    outcomes = []
    for index, (old, new) in enumerate(plan):
        try:
            reclaim(syncer, old, new, records)
        except (OSError, RuntimeError, ValueError) as exc:
            outcomes.append(type(exc).__name__)
        else:
            outcomes.append("ok")
            records[new.canonical_name] = new
        for action in hooks.get(index, ()):
            action()
    denied_all.clear()
    after = set(base.rglob("*"))
    survivors = {(os.path.relpath(path, base), path.is_symlink()) for path in after}
    return outcomes, survivors, len(before - after)


def test_reclaim_never_deletes_what_main_keeps(make_config, tmp_path, monkeypatch):
    """Random libraries: the new reclaim deletes a subset of main's, in fact the same.

    STUDIOLINK_RECLAIM_SEEDS and STUDIOLINK_RECLAIM_SEED0 run more seeds.
    """
    count = int(os.environ.get("STUDIOLINK_RECLAIM_SEEDS", "250"))
    first = int(os.environ.get("STUDIOLINK_RECLAIM_SEED0", "0"))
    template = make_config()
    denied: set[str] = set()
    real_scandir = os.scandir

    def scandir(path="."):
        if not isinstance(path, int) and os.path.realpath(path) in denied:
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    seen = Counter()
    for seed in range(first, first + count):
        base = tmp_path / str(seed)
        expected, kept, deleted = play(
            base / "main", template, seed, main_reclaim, denied
        )
        actual, left, _ = play(base / "new", template, seed, Syncer._reclaim, denied)
        assert left >= kept, f"seed {seed} deleted {sorted(kept - left)}"
        assert (actual, left) == (expected, kept), f"seed {seed}"
        seen.update(expected)
        seen["deleted"] += deleted
        shutil.rmtree(base, ignore_errors=True)
    print(f"seeds {first}..{first + count - 1}: {dict(seen)}")
    # The seeds really cover deletions as well as each way main keeps files.
    assert seen["ok"] and seen["ValueError"] and seen["deleted"], seen
