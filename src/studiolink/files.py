"""Verify, link and safely remove import files."""

from __future__ import annotations

import logging
import os
import shutil
import sys
from collections.abc import Collection
from pathlib import Path

from studiolink.models import (
    LinkMode,
    ModelReadiness,
    OllamaArtifact,
    OllamaModel,
    SyncedArtifact,
    SyncRecord,
)

logger = logging.getLogger("studiolink")

# Where imports are staged, inside LM Studio's models directory.
TRANSACTIONS = ".studiolink-transactions"

_SHARING_VIOLATION = 32
_PRIVILEGE_NOT_HELD = 1314
SYMLINK_REFUSED = (
    "Windows did not allow creating a symbolic link; turn on Developer Mode in "
    "Windows Settings, or use --hard-link or --copy"
)
IN_USE = "{} is open in another program; close that program and try again"


def link_target(path: Path) -> Path:
    """Return the absolute path a symlink points to, without following chains.

    Windows reports absolute targets in their ``\\\\?\\`` extended-length
    form, which never compares equal to the paths StudioLink records, so strip
    it before resolving the target against the link's directory.
    """
    raw = os.readlink(path)
    if os.name == "nt":
        if raw.startswith("\\\\?\\UNC\\"):
            raw = "\\\\" + raw[len("\\\\?\\UNC\\") :]
        elif raw.startswith("\\\\?\\"):
            raw = raw[len("\\\\?\\") :]
    return Path(os.path.abspath(path.parent / raw))


def same_file(left: Path, right: Path) -> bool:
    """Whether two paths reach the same file, through hard links or symlinks."""
    try:
        left_stat, right_stat = left.stat(), right.stat()
    except OSError:
        return False
    if left_stat.st_ino == 0 or right_stat.st_ino == 0:
        # Filesystems without file ids (FAT/exFAT) report inode 0, which
        # would make every file on the volume compare equal and reuse a
        # stale alias. Identity is unknowable there, so never match.
        return False
    return (left_stat.st_dev, left_stat.st_ino) == (
        right_stat.st_dev,
        right_stat.st_ino,
    )


def identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def matches_identity(path: Path, recorded: tuple[int, int, int, int]) -> bool:
    """Whether ``path`` is still the file whose identity was recorded.

    The device number is stored but never compared: Linux renumbers devices
    across reboots (btrfs subvolumes get anonymous ids at mount time, NVMe
    drives can enumerate in a different order), which would disown every
    import. Inode, size and nanosecond mtime at a fixed path still pin the file.
    """
    return identity(path)[1:] == recorded[1:]


def clone_or_copy(source: Path, target: Path) -> None:
    """Copy ``source`` to the new file ``target``, sharing disk blocks if possible.

    On Linux filesystems with reflinks (btrfs, XFS) the copy is a clone: instant,
    no extra space, and still an independent file that survives changes to or
    deletion of the source. ``shutil.copyfile`` only clones from Python 3.14 on.
    Anywhere a clone is refused, an ordinary copy runs and reports real errors.
    """
    if sys.platform == "linux":
        import fcntl

        try:
            with source.open("rb") as src, target.open("wb") as dst:
                fcntl.ioctl(dst.fileno(), fcntl.FICLONE, src.fileno())
        except (AttributeError, OSError):
            # No reflinks here (EXDEV, EOPNOTSUPP, ...), or a Python built
            # without FICLONE; never leave the empty file behind, and let the
            # ordinary copy report real errors.
            target.unlink(missing_ok=True)
        else:
            return
    shutil.copyfile(source, target)


def equal_contents(left: Path, right: Path) -> bool:
    """Compare without allocating model-sized buffers or writing more copies."""
    try:
        if left.stat().st_size != right.stat().st_size:
            return False
        with left.open("rb") as a, right.open("rb") as b:
            while chunk := a.read(1024 * 1024):
                if chunk != b.read(len(chunk)):
                    return False
            return not b.read(1)
    except OSError:
        return False


def _contained(root: Path, path: Path) -> Path:
    """Spell ``path`` under the configured root, rejecting escapes.

    Only the parent is resolved: the imported file itself may be a symlink to
    Ollama. Re-expressing the resolved parent under ``root`` gives one spelling
    per destination even when the root or a directory below it is a symlink,
    so destinations compare equal wherever they were recorded.
    """
    try:
        relative = path.parent.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValueError(
            f"Import directory resolves outside the configured models directory: {path}"
        ) from None
    return root.absolute().joinpath(relative, path.name)


def destination_path(root: Path, user_repo: str, filename: str) -> Path:
    parts = user_repo.split("/")
    if len(parts) != 2 or any(p in ("", ".", "..") or "\\" in p for p in parts):
        raise ValueError(f"Invalid import repository: {user_repo}")
    return _contained(root, root.absolute().joinpath(*parts, Path(filename).name))


def artifact_destination(
    record: SyncRecord, artifact: SyncedArtifact, root: Path
) -> Path:
    if artifact.imported_model_path is not None:
        try:
            return _contained(root, artifact.imported_model_path)
        except ValueError:
            # LM Studio's library may have moved since the record was saved.
            # Check its expected location under the new root; never delete
            # the old path.
            pass
    return destination_path(root, record.user_repo, artifact.import_alias_path.name)


def _is_retimed_hard_link(
    record: SyncRecord, artifact: SyncedArtifact, path: Path
) -> bool:
    """Whether only the modification time of a hard-linked import changed.

    Ollama updates a blob's modification time when another model reuses it, and
    a hard-linked import is that same file. Accept the new time only while the
    recorded file is still linked to the staging alias or the blob; the alias
    outlives a blob Ollama deleted.
    """
    if (
        record.link_mode is not LinkMode.HARD_LINK
        or artifact.imported_identity is None
        or path.is_symlink()
        or identity(path)[1:3] != artifact.imported_identity[1:3]
    ):
        return False
    return any(
        same_file(path, source)
        for source in (artifact.import_alias_path, artifact.blob_path)
    )


def owns_destination(record: SyncRecord, artifact: SyncedArtifact, path: Path) -> bool:
    try:
        if artifact.imported_identity is not None:
            return matches_identity(
                path, artifact.imported_identity
            ) or _is_retimed_hard_link(record, artifact, path)
        # Legacy records have no file identity. Require evidence before removal.
        if path.is_symlink():
            return link_target(path) == artifact.import_alias_path.absolute()
        for source in (artifact.import_alias_path, artifact.blob_path):
            if same_file(path, source):
                return True
            if record.link_mode is LinkMode.COPY and equal_contents(path, source):
                return True
    except OSError:
        pass
    return False


def healthy_destination(
    path: Path,
    blob: Path,
    mode: LinkMode,
    artifact: SyncedArtifact | None = None,
    *,
    compare_contents: bool = True,
) -> bool:
    """Check an import against its blob.

    For copies without a recorded identity this reads both files in full, so
    callers that just watched ``lms`` write the copy pass
    ``compare_contents=False``: the type and size checks are enough there, and
    the identity recorded afterwards makes later checks cheap.
    """
    try:
        if not path.is_file():
            return False
        if mode is LinkMode.HARD_LINK:
            return not path.is_symlink() and same_file(path, blob)
        if mode is LinkMode.SYMBOLIC_LINK:
            return path.is_symlink() and same_file(path, blob)
        if path.is_symlink() or same_file(path, blob):
            return False
        if path.stat().st_size != blob.stat().st_size:
            return False
        if artifact is not None and artifact.imported_identity is not None:
            if matches_identity(path, artifact.imported_identity):
                return True
            # exFAT, FAT and some network mounts renumber inodes on remount, so a
            # changed identity alone does not mean changed contents.
        return not compare_contents or equal_contents(path, blob)
    except OSError:
        return False


def intact_destination(
    path: Path, source: OllamaArtifact, mode: LinkMode, artifact: SyncedArtifact
) -> bool:
    """Check an import against its Ollama blob, or its own identity if that's gone."""
    blob = source.blob_path
    if source.readiness is ModelReadiness.INVALID or blob is None:
        return False
    # Check the blob now rather than trusting the scan: it may have gone since.
    if blob.exists():
        return healthy_destination(path, blob, mode, artifact)
    # A hard link or copy keeps working without the blob, but only an unchanged
    # file StudioLink recorded is evidence that it still holds those weights. A
    # symlink's own identity says nothing about the weights it reaches.
    try:
        return (
            artifact.imported_identity is not None
            and path.is_file()
            and not path.is_symlink()
            and matches_identity(path, artifact.imported_identity)
        )
    except OSError:
        return False


def is_synced(model: OllamaModel, record: SyncRecord | None, models_dir: Path) -> bool:
    """A saved digest is insufficient: every imported file must still work.

    An import whose Ollama blob has since gone missing still counts while the
    file is verifiably the one StudioLink created; it needs nothing from Ollama.
    """
    if record is None or model.readiness is ModelReadiness.INVALID:
        return False
    sources = model.artifacts
    expected = tuple((artifact.role, artifact.digest) for artifact in sources)
    actual = tuple((artifact.role, artifact.digest) for artifact in record.artifacts)
    if not sources or actual != expected:
        return False
    if len(sources) > 1 and not record.vision_confirmed:
        return False
    try:
        for source, artifact in zip(sources, record.artifacts):
            target = artifact_destination(record, artifact, models_dir)
            # LM Studio does not list files without this extension; ``--direct``
            # imports made by 0.3.0 and earlier lack it and are made again.
            if target.suffix != ".gguf":
                return False
            if not intact_destination(target, source, record.link_mode, artifact):
                return False
    except (OSError, ValueError):
        return False
    return True


def remove_empty_parents(path: Path, root: Path) -> None:
    """Remove the now-empty repository folders an import lived in, below ``root``."""
    root = root.absolute()
    parent = path.absolute().parent
    while parent != root and root in parent.parents:
        try:
            parent.rmdir()
        except OSError:
            return
        parent = parent.parent


def remove_import(
    record: SyncRecord, root: Path, staging: Path, *, keep: set[Path]
) -> None:
    """Remove an import's files, sparing any a user's own symlink still needs."""
    references = SymlinkReferences(root)
    if references.errors:
        # Without a full scan a user's link could go unseen; leave the old
        # import in place rather than risk breaking it.
        logger.warning(
            "Keeping the previous import of %s: could not scan %s for links (%s)",
            record.canonical_name,
            root,
            "; ".join(references.errors),
        )
        return
    for artifact in record.artifacts:
        path = artifact_destination(record, artifact, root)
        if path not in keep and (path.exists() or path.is_symlink()):
            if not owns_destination(record, artifact, path):
                raise RuntimeError(
                    f"Refusing to remove a changed or unverified import: {path}"
                )
            if references.protects(path):
                # A symlink StudioLink did not make still points here; deleting
                # it could destroy the last copy of the weights.
                logger.warning(
                    "Keeping %s: a symbolic link in LM Studio still points to it",
                    path,
                )
                continue
            path.unlink()
            remove_empty_parents(path, root)
    for artifact in record.artifacts:
        alias = artifact.import_alias_path
        if alias.parent.resolve() == staging.resolve() and alias not in keep:
            if not references.protects(alias):
                alias.unlink(missing_ok=True)


def open_elsewhere(path: Path) -> bool:
    """Whether another program holds ``path`` open so that it cannot be deleted.

    Only Windows refuses that, and only for the hard link that was opened, so
    Ollama using its blob does not count. Asking first keeps a sync or prune
    from stopping halfway through a model's files.
    """
    if os.name != "nt":
        return False
    try:
        # Needs the same access as deleting, and changes nothing.
        os.rename(path, path)
    except OSError as exc:
        return getattr(exc, "winerror", None) == _SHARING_VIOLATION
    return False


def explain(exc: BaseException) -> str:
    """An error message for users, with a way forward where there is one.

    ``str(OSError)`` shows paths as Python literals, doubling every backslash.
    """
    if not isinstance(exc, OSError) or not exc.strerror:
        return str(exc)
    winerror = getattr(exc, "winerror", None)
    if winerror == _PRIVILEGE_NOT_HELD:
        return SYMLINK_REFUSED
    if exc.filename is None:
        return str(exc)
    if winerror == _SHARING_VIOLATION:
        return IN_USE.format(exc.filename)
    paths = " -> ".join(str(p) for p in (exc.filename, exc.filename2) if p is not None)
    return f"{exc.strerror}: {paths}"


def _is_link(path: Path) -> bool:
    # Windows junctions are not symlinks to Python, but users make them with
    # `mklink /J` (no Developer Mode needed) and they break the same way.
    return path.is_symlink() or path.is_junction()


def _check_enterable(entry: str) -> None:
    """Raise if the folder holding ``entry`` can be listed but not entered."""
    try:
        os.lstat(entry)
    except FileNotFoundError:
        pass  # Deleted since the listing; the folder itself is fine.


def _canonical(path: Path) -> Path:
    """One spelling per entry: real parent directory plus the entry's own name.

    The entry itself is not resolved, because it may be a link we are asking
    about; resolving every directory above it makes a link spelled through
    the real path match a destination spelled through a symlinked root.
    """
    path = Path(os.path.abspath(path))
    return Path(
        os.path.normcase(os.path.join(os.path.realpath(path.parent), path.name))
    )


class SymlinkReferences:
    """Every link under the LM Studio models directory, keyed by what it targets."""

    def __init__(self, root: Path) -> None:
        self._keys: dict[Path, Path] = {}
        # The root is fully resolved: entry keys resolve their parents, so a
        # symlinked models directory must compare in its real spelling too.
        self.root = Path(os.path.normcase(os.path.realpath(root)))
        self.errors: list[str] = []
        self._targets: dict[Path, set[Path]] = {}
        # Links, including Windows junctions, are recorded and never entered: a
        # junction pointing back up the tree would loop until paths overflow.
        # Types come from the listing, so files cost no system call each.
        pending = [os.fspath(root)]
        transactions = os.path.join(root, TRANSACTIONS)
        while pending:
            directory = pending.pop()
            links: list[Path] = []
            subdirs: list[str] = []
            probe: str | None = None
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        probe = entry.path
                        try:
                            if entry.is_symlink() or entry.is_junction():
                                links.append(Path(entry.path))
                            elif entry.is_dir(follow_symlinks=False):
                                # StudioLink's own work folder holds no links of
                                # the user, and an unreadable leftover in it must
                                # not stop every cleanup.
                                if entry.path != transactions:
                                    subdirs.append(entry.path)
                        except OSError as exc:
                            self.errors.append(str(exc))
                if probe is not None:
                    _check_enterable(probe)
            except OSError as exc:
                # A folder that could not be read in full; the error alone
                # already stops any removal.
                self.errors.append(str(exc))
                continue
            for link in links:
                try:
                    target = self._key(link_target(link))
                except OSError as exc:
                    self.errors.append(str(exc))
                    continue
                self._targets.setdefault(target, set()).add(link)
            pending.extend(reversed(subdirs))

    def protects(self, path: Path, *, removed: Collection[Path] = ()) -> bool:
        """Whether a link that still exists depends on ``path``.

        A link to a directory that holds ``path`` counts too, as long as that
        directory is below the models root.
        """
        key = self._key(path)
        candidates = [key]
        candidates.extend(
            parent
            for parent in key.parents
            if parent != self.root and parent.is_relative_to(self.root)
        )
        links = [
            link
            for candidate in candidates
            for link in self._targets.get(candidate, ())
        ]
        if not links:
            return False
        # Only spelled out when a link is involved: prune passes a set of
        # removed paths that grows with every file it deletes.
        gone = {self._key(p) for p in removed}
        return any(self._key(link) not in gone and _is_link(link) for link in links)

    def _key(self, path: Path) -> Path:
        # Cached: prune asks about a growing set of removed paths per call.
        key = self._keys.get(path)
        if key is None:
            key = self._keys[path] = _canonical(path)
        return key


def existing_ancestor(path: Path) -> Path:
    """The nearest directory that exists, where a probe stands in for ``path``."""
    path = path.absolute()
    while not path.is_dir() and path != path.parent:
        path = path.parent
    return path


def _probe(directory: Path, create) -> OSError | None:
    probe = existing_ancestor(directory) / f".studiolink-probe-{os.getpid()}"
    try:
        probe.unlink(missing_ok=True)
        create(probe)
    except OSError as exc:
        return exc
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
    return None


def probe_hard_link(source: Path, directory: Path) -> OSError | None:
    """Try hard-linking ``source`` into ``directory`` (or the ancestor it will be created in).

    A real link catches what device ids cannot: btrfs subvolumes and bind
    mounts on one disk, and Linux fs.protected_hardlinks on blobs owned by the
    ``ollama`` service user.
    """
    return _probe(directory, lambda probe: os.link(source, probe))


def probe_symlink(source: Path, directory: Path) -> OSError | None:
    """Try creating a symlink to ``source`` (Windows needs Developer Mode)."""
    return _probe(directory, lambda probe: probe.symlink_to(source.absolute()))


def choose_link_mode(
    source: Path | None, directories: list[Path]
) -> tuple[LinkMode, str]:
    """Pick the cheapest import mode that works from ``source`` into ``directories``.

    Hard links cost no space and survive Ollama deleting the blob; symlinks
    cost no space but break if the blob goes; copies always work.
    """
    if source is None:
        return LinkMode.HARD_LINK, "no Ollama blobs to probe yet"
    failures = [
        f"{directory}: {exc.strerror or exc}"
        for directory in directories
        if (exc := probe_hard_link(source, directory)) is not None
    ]
    if not failures:
        return LinkMode.HARD_LINK, "hard links work"
    reason = "hard links unavailable (" + "; ".join(failures) + ")"
    symlink_failure = next(
        (exc for directory in directories if (exc := probe_symlink(source, directory))),
        None,
    )
    if symlink_failure is None:
        return LinkMode.SYMBOLIC_LINK, reason
    return (
        LinkMode.COPY,
        f"{reason}; symlinks unavailable ({symlink_failure.strerror or symlink_failure})",
    )
