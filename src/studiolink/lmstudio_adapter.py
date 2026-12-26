from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from studiolink.config import StudioLinkConfig, lmstudio_models_directory
from studiolink.files import (
    SYMLINK_REFUSED,
    destination_path,
    healthy_destination,
    link_target,
)
from studiolink.models import ImportResult, LinkMode, LMStudioModel
from studiolink.transactions import TRANSACTIONS, import_transaction, publish_import

DEFAULT_TIMEOUT = 60
# Importing with --copy moves multi-GB GGUF files; give it an hour instead of
# the short timeout used for probes and link imports, which move no data.
IMPORT_TIMEOUT = 3600


class LMStudioError(Exception):
    """Raised when LM Studio CLI command fails."""


class LMStudioTimeoutError(LMStudioError):
    """Raised when an LM Studio CLI command did not finish in time."""


class LMStudioAdapter:
    def __init__(self, config: StudioLinkConfig) -> None:
        # First timeout of each short-limit lms command ("ls", link "import").
        # A hung lms would otherwise cost a full timeout per model or bundle.
        # An adapter lives for one CLI run, so the next run tries again.
        self._timed_out: dict[str, LMStudioTimeoutError] = {}
        self.config = config
        # Link modes for which a real ``lms import`` made exactly the link we
        # would make in our transaction directory, proving lms and StudioLink
        # use the same models folder, with the facts lms found it from then.
        self._verified_link_modes: dict[LinkMode, tuple[str | None, ...]] = {}

    def get_version(self) -> str | None:
        result = self._run("--version", failure="Failed to get LM Studio version")
        output = "\n".join(part for part in (result.stdout, result.stderr) if part)
        return output.strip() or None

    def get_import_capabilities(self) -> set[LinkMode]:
        result = self._run(
            "import", "--help", failure="Failed to get LM Studio import capabilities"
        )
        help_text = "\n".join(part for part in (result.stdout, result.stderr) if part)
        return {mode for mode in LinkMode if mode.lms_flag in help_text}

    def list_models(self) -> tuple[LMStudioModel, ...]:
        result = self._run_unless_timed_out(
            "ls", "--json", failure="Failed to list LM Studio models"
        )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise LMStudioError(
                f"LM Studio returned invalid model inventory JSON: {exc}"
            ) from exc
        if not isinstance(payload, list):
            raise LMStudioError("LM Studio model inventory was not a JSON list")
        if not all(isinstance(item, dict) for item in payload):
            raise LMStudioError("LM Studio model inventory contained an invalid entry")
        return tuple(
            LMStudioModel(
                path=str(item.get("path", "")), vision=item.get("vision") is True
            )
            for item in payload
        )

    def import_model(
        self,
        source_path: str,
        *,
        user_repo: str,
        link_mode: LinkMode,
        filename: str | None = None,
    ) -> ImportResult:
        """Import one file into ``user_repo`` without overwriting anything.

        It is published as ``filename``, or under its own name without one.

        The file is staged in a transaction directory, checked, then published.
        Copies always run ``lms import``. A link mode runs ``lms import`` until
        one import of that mode leaves exactly the link StudioLink would make,
        and nothing else, in the transaction directory, which proves lms uses
        this models folder. Later imports of that mode on this adapter create
        the link directly while what lms reads to find that folder is
        unchanged, falling back to lms if that fails. Such results have an
        empty ``command``.
        """
        actual_directory = lmstudio_models_directory(Path.home())
        if actual_directory.resolve() != self.config.lmstudio_models_dir.resolve():
            raise LMStudioError(
                "StudioLink's models directory differs from LM Studio's models directory "
                f"({actual_directory}); update LM Studio's models setting or "
                "STUDIOLINK_LMSTUDIO_MODELS_DIR before importing"
            )
        source = Path(source_path).absolute()
        target = destination_path(
            self.config.lmstudio_models_dir, user_repo, filename or source.name
        )
        if target.exists() or target.is_symlink():
            raise LMStudioError(f"Import destination already exists: {target}")
        with import_transaction(self.config.lmstudio_models_dir, source.name) as staged:
            facts = self._lms_home_facts()
            if self._verified_link_modes.get(link_mode, facts) != facts:
                # LM Studio's home or settings changed: prove the folder again.
                del self._verified_link_modes[link_mode]
            if link_mode in self._verified_link_modes and self._link_directly(
                source, staged, link_mode
            ):
                publish_import(staged, target)
                return ImportResult(command=(), stdout=f"Imported model to {target}")
            arguments = [
                "import",
                str(source),
                "--yes",
                "--user-repo",
                f"{TRANSACTIONS}/{staged.parent.name}",
                link_mode.lms_flag,
            ]
            failure = f"LM Studio import failed for {source_path}"
            entries = set(os.listdir(staged.parent))
            try:
                if link_mode is LinkMode.COPY:
                    # Never short-circuited: each copy may be legitimately slow.
                    self._run(*arguments, failure=failure, timeout=IMPORT_TIMEOUT)
                else:
                    self._run_unless_timed_out(*arguments, failure=failure)
            except LMStudioError as exc:
                error = exc.__cause__
                if not isinstance(error, subprocess.CalledProcessError):
                    raise  # timed out, skipped, or lms could not be started
                # lms may report an import failure on stdout only.
                details = error.stderr or error.stdout or ""
                if (
                    os.name == "nt"
                    and link_mode is LinkMode.SYMBOLIC_LINK
                    and "EPERM" in details
                ):
                    details = f"{SYMLINK_REFUSED} ({details.strip()})"
                raise LMStudioError(f"{failure}: {details}") from error
            if not healthy_destination(
                staged, source, link_mode, compare_contents=False
            ):
                raise LMStudioError(f"LM Studio produced an invalid {link_mode} import")
            trusted = (
                link_mode is not LinkMode.COPY
                and set(os.listdir(staged.parent)) == entries | {staged.name}
                and _same_link(staged, source, link_mode)
            )
            publish_import(staged, target)
            if trusted:
                self._verified_link_modes[link_mode] = facts
            return ImportResult(
                command=(str(self.config.lms_exe), *arguments),
                stdout=f"Imported model to {target}",
            )

    def _run_unless_timed_out(
        self, *arguments: str, failure: str
    ) -> subprocess.CompletedProcess[str]:
        """Run a short-limit command, unless it already timed out on this adapter.

        Only timeouts are remembered; a failed or missing lms is tried again.
        """
        name = arguments[0]
        earlier = self._timed_out.get(name)
        if earlier is not None:
            raise LMStudioError(
                f"Skipped: lms {name} already timed out during this run and was "
                f"not tried again. {earlier}"
            )
        try:
            return self._run(*arguments, failure=failure)
        except LMStudioTimeoutError as exc:
            self._timed_out[name] = exc
            raise

    def _lms_home_facts(self) -> tuple[str | None, ...]:
        """What ``lms`` reads to find its models folder, cheap to compare.

        ``lms`` (findLMStudioHome) uses the path in
        ``~/.lmstudio-home-pointer``, else ``~/.cache/lm-studio`` if present,
        else ``~/.lmstudio``, and writes the pointer when it is missing; the
        folder is that home's ``settings.json`` ``downloadsFolder``.
        """
        home = Path(os.path.realpath(Path.home()))
        pointer = _read_text(home / ".lmstudio-home-pointer")
        if pointer is not None:
            lms_home = Path(pointer.strip())
        elif (home / ".cache" / "lm-studio").exists():
            lms_home = home / ".cache" / "lm-studio"
        else:
            lms_home = home / ".lmstudio"
        return (
            str(home),
            pointer,
            str(lms_home),
            _read_text(lms_home / "settings.json"),
            str(self.config.lmstudio_models_dir.resolve()),
        )

    @staticmethod
    def _link_directly(source: Path, staged: Path, link_mode: LinkMode) -> bool:
        """Create the link ``lms import`` would create, without launching lms.

        In link modes lms only runs ``link(source, staged)`` or
        ``symlink(source, staged)``; it never notifies LM Studio. Returns
        False, leaving nothing staged, when the link fails or is not what lms
        would have made, so the caller can run lms and keep its errors.
        """
        try:
            if link_mode is LinkMode.HARD_LINK:
                # link(2) links the path itself, like node's fs.link.
                if os.link in os.supports_follow_symlinks:
                    os.link(source, staged, follow_symlinks=False)
                else:
                    os.link(source, staged)
            else:
                staged.symlink_to(source)
            if healthy_destination(staged, source, link_mode, compare_contents=False):
                return True
        except OSError:
            pass
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass
        return False

    def _run(
        self, *arguments: str, failure: str, timeout: int | None = None
    ) -> subprocess.CompletedProcess[str]:
        command = [str(self.config.lms_exe), *arguments]
        timeout = timeout or DEFAULT_TIMEOUT
        try:
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=timeout,
            )
        except subprocess.CalledProcessError as exc:
            raise LMStudioError(f"{failure}: {exc.stderr}") from exc
        except subprocess.TimeoutExpired as exc:
            raise LMStudioTimeoutError(
                f"LM Studio command timed out after {timeout}s: {' '.join(command)}"
            ) from exc
        except OSError as exc:
            raise LMStudioError(
                f"Could not run LM Studio CLI {command[0]}: {exc}"
            ) from exc


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):  # ValueError: a NUL byte in the pointer's path
        return None


def _same_link(staged: Path, source: Path, link_mode: LinkMode) -> bool:
    """Whether lms made the link :meth:`LMStudioAdapter._link_directly` makes."""
    try:
        if link_mode is LinkMode.HARD_LINK:
            return not staged.is_symlink()
        # The text symlink_to(source) writes; Windows may report \\?\ forms.
        text = os.readlink(staged)
        return text == str(source) or (
            os.name == "nt" and os.path.isabs(text) and link_target(staged) == source
        )
    except OSError:
        return False
