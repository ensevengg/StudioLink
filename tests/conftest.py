from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Make the src tree importable when running from a checkout without
# installing (CI installs the package, so this is a no-op there).
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import studiolink.lmstudio_adapter as adapter_module  # noqa: E402
from studiolink.config import StudioLinkConfig  # noqa: E402
from studiolink.lmstudio_adapter import LMStudioError  # noqa: E402
from studiolink.models import (  # noqa: E402
    ArtifactRole,
    ImportResult,
    LinkMode,
    LMStudioModel,
    OllamaArtifact,
    OllamaModel,
    SyncedArtifact,
    SyncRecord,
)
from studiolink.transactions import TRANSACTIONS  # noqa: E402

MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
PROJECTOR_MEDIA_TYPE = "application/vnd.ollama.image.projector"
DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64
LINK_MODES = [LinkMode.HARD_LINK, LinkMode.SYMBOLIC_LINK]
PROJECTOR_DIGEST = "sha256:" + "c" * 64

STUDIO_ENV_VARS = (
    "STUDIOLINK_OLLAMA_EXE",
    "STUDIOLINK_LMS_EXE",
    "STUDIOLINK_OLLAMA_MODELS_DIR",
    "STUDIOLINK_LMSTUDIO_MODELS_DIR",
    "STUDIOLINK_STATE_DIR",
    "OLLAMA_MODELS",
)


# Windows without Developer Mode refuses symlinks. A test that then fails says
# nothing about StudioLink, so it is skipped; tests that pass anyway still count.
# CI can create symlinks, so nothing is skipped there.
_refused_symlinks: list[OSError] = []


def _watch_for_refused_symlinks() -> None:
    create = os.symlink

    def symlink(*args, **kwargs):
        try:
            create(*args, **kwargs)
        except OSError as exc:
            caller = sys._getframe(1)
            while caller and caller.f_globals["__name__"].startswith("pathlib"):
                caller = caller.f_back
            # pytest tries one for every tmp_path and does not mind a refusal.
            by_pytest = caller and caller.f_globals["__name__"].startswith("_pytest")
            if getattr(exc, "winerror", None) == 1314 and not by_pytest:
                _refused_symlinks.append(exc)
            raise

    with tempfile.TemporaryDirectory() as folder:
        try:
            symlink("target", os.path.join(folder, "link"))
        except OSError:
            os.symlink = symlink


_watch_for_refused_symlinks()


def pytest_runtest_logstart() -> None:
    _refused_symlinks.clear()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item):
    report = yield
    if report.failed and _refused_symlinks:
        report.outcome = "skipped"
        reason = f"Skipped: symlinks unavailable: {_refused_symlinks[0].strerror}"
        report.longrepr = (str(item.path), item.location[1] or 0, reason)
    return report


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Keep tests hermetic against StudioLink/Ollama env vars on the host."""
    for name in STUDIO_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def config_at(root: Path, **overrides) -> StudioLinkConfig:
    models_dir = root / "ollama" / "models"
    state_dir = root / "studiolink"
    values = dict(
        ollama_exe=root / "bin" / "ollama.exe",
        lms_exe=root / "bin" / "lms.exe",
        ollama_models_dir=models_dir,
        ollama_manifests_dir=models_dir / "manifests",
        ollama_blobs_dir=models_dir / "blobs",
        lmstudio_models_dir=root / "lmstudio" / "models",
        state_file=state_dir / "state.json",
        import_staging_dir=state_dir / "imports",
    )
    values.update(overrides)
    return StudioLinkConfig(**values)


@pytest.fixture
def make_config(tmp_path):
    return lambda **overrides: config_at(tmp_path, **overrides)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A throwaway home, so reading what lms reads never touches the real one."""
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))
    return path


def upsert(store, record) -> None:
    store.save({**store.get_all_records(), record.canonical_name: record})


def blob_filename(digest: str) -> str:
    return digest.replace(":", "-")


def write_blob(config: StudioLinkConfig, digest: str, *, gguf: bool = True) -> Path:
    config.ollama_blobs_dir.mkdir(parents=True, exist_ok=True)
    path = config.ollama_blobs_dir / blob_filename(digest)
    header = b"GGUF" if gguf else b"XXXX"
    path.write_bytes(header + b"0" * 8)
    return path


def write_manifest(
    config: StudioLinkConfig,
    *,
    registry: str = "registry.ollama.ai",
    namespace: str = "library",
    repository: str = "llama3",
    tag: str = "1b",
    digest: str = DIGEST_A,
    size: int = 12,
    content: object | None = None,
    raw_text: str | None = None,
) -> Path:
    manifest_path = (
        config.ollama_manifests_dir / registry / namespace / repository / tag
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_text is not None:
        manifest_path.write_text(raw_text, encoding="utf-8")
        return manifest_path
    if content is None:
        content = {
            "schemaVersion": 2,
            "layers": [{"mediaType": MODEL_MEDIA_TYPE, "digest": digest, "size": size}],
        }
    manifest_path.write_text(json.dumps(content), encoding="utf-8")
    return manifest_path


def write_bundle(
    config: StudioLinkConfig,
    model_digest: str = DIGEST_A,
    projector_digest: str = PROJECTOR_DIGEST,
    *,
    model_first: bool = True,
    tag: str = "1b",
    blobs: bool = True,
) -> Path:
    """Write a llava manifest with a projector layer, plus any missing blobs."""
    layers = [
        {"mediaType": MODEL_MEDIA_TYPE, "digest": model_digest},
        {"mediaType": PROJECTOR_MEDIA_TYPE, "digest": projector_digest},
    ]
    if not model_first:
        layers.reverse()
    manifest = write_manifest(
        config, repository="llava", tag=tag, content={"layers": layers}
    )
    for digest in (model_digest, projector_digest) if blobs else ():
        # Rewriting an existing blob would change its mtime and so the
        # recorded identity of every import hard-linked to it.
        if not (config.ollama_blobs_dir / blob_filename(digest)).exists():
            write_blob(config, digest)
    return manifest


def make_ollama_model(
    canonical_name: str = "llama3:1b",
    digest: str | None = DIGEST_A,
    *,
    registry: str = "registry.ollama.ai",
    namespace: str = "library",
    repository: str | None = None,
    tag: str | None = None,
    gguf_valid: bool = True,
    issues: tuple[str, ...] = (),
    blob_path: Path | None = Path("blob"),
) -> OllamaModel:
    repo, _, tg = canonical_name.rpartition(":")
    # Like a scanned manifest, a model with a blob has one model artifact.
    artifacts = ()
    if digest is not None and blob_path is not None:
        artifacts = (
            OllamaArtifact(
                role=ArtifactRole.MODEL,
                media_type=MODEL_MEDIA_TYPE,
                digest=digest,
                blob_path=blob_path,
                gguf_valid=gguf_valid,
                issues=tuple(issues),
            ),
        )
    return OllamaModel(
        canonical_name=canonical_name,
        fully_qualified_name=f"{registry}/{namespace}/{repo or repository}:{tg}",
        registry=registry,
        namespace=namespace,
        repository=repository or repo,
        tag=tag or tg,
        manifest_path=Path("manifest"),
        model_digest=digest,
        blob_path=blob_path,
        gguf_valid=gguf_valid,
        issues=tuple(issues),
        artifacts=artifacts,
    )


def make_sync_record(
    canonical_name: str = "llama3:1b", digest: str = DIGEST_A
) -> SyncRecord:
    return SyncRecord(
        canonical_name=canonical_name,
        user_repo="ollama/llama3",
        link_mode=LinkMode.HARD_LINK,
        imported_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        artifacts=(
            SyncedArtifact(
                role=ArtifactRole.MODEL,
                digest=digest,
                blob_path=Path("blob"),
                import_alias_path=Path("alias"),
            ),
        ),
    )


class FakeLMStudio:
    """In-memory LMStudioPort double."""

    def __init__(self, config: StudioLinkConfig | None = None) -> None:
        self.calls: list[dict] = []
        self.fail_for: set[str] = set()
        # With a config, imports and inventory use its LM Studio directory.
        self.config = config
        self.inventory_override: tuple[LMStudioModel, ...] | None = None

    def _root(self) -> Path | None:
        return self.config.lmstudio_models_dir if self.config else None

    def get_version(self) -> str | None:
        return "0.3.17 (fake)"

    def get_import_capabilities(self) -> set[LinkMode]:
        return {LinkMode.HARD_LINK, LinkMode.COPY, LinkMode.SYMBOLIC_LINK}

    def list_models(self) -> tuple[LMStudioModel, ...]:
        if self.inventory_override is not None:
            return self.inventory_override
        root = self._root()
        if root is None or not root.exists():
            return ()
        inventory = []
        for path in root.rglob("*.gguf"):
            if path.name.startswith("mmproj-"):
                continue
            relative = path.relative_to(root)
            inventory.append(
                LMStudioModel(
                    path=relative.as_posix(),
                    vision=any(path.parent.glob("mmproj-*.gguf")),
                )
            )
        return tuple(inventory)

    def import_model(
        self,
        source_path: str,
        *,
        user_repo: str,
        link_mode: LinkMode,
        filename: str | None = None,
    ) -> ImportResult:
        self.calls.append(
            {"source_path": source_path, "user_repo": user_repo, "link_mode": link_mode}
        )
        if source_path in self.fail_for:
            raise LMStudioError(f"LM Studio import failed for {source_path}: boom")
        root = self._root()
        if root is not None:
            target = root / user_repo / (filename or Path(source_path).name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if link_mode is LinkMode.HARD_LINK:
                os.link(source_path, target)
            elif link_mode is LinkMode.SYMBOLIC_LINK:
                target.symlink_to(source_path)
            else:
                shutil.copyfile(source_path, target)
        return ImportResult(
            command=("lms", "import", source_path), stdout="imported successfully"
        )


class FakeLmsCli:
    """Stands in for subprocess.run as an ``lms`` that imports into ``root``.

    ``hang`` and ``fail`` name lms commands; ``behaviour(count, command)`` may
    return an import's result instead.
    """

    def __init__(self, root: Path, behaviour=None) -> None:
        self.root = root
        self.behaviour = behaviour
        self.launches: list[tuple[str, float | None]] = []
        self.imports: list[list[str]] = []
        self.hang: set[str] = set()
        self.fail: set[str] = set()
        self.missing = False

    def count(self, name: str) -> int:
        return sum(1 for launched, _ in self.launches if launched == name)

    def __call__(self, command, **kwargs):
        name = command[1]
        self.launches.append((name, kwargs.get("timeout")))
        if self.missing:
            raise FileNotFoundError("lms is missing")
        if name in self.hang:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if name in self.fail:
            raise subprocess.CalledProcessError(1, command, "", "lms broke")
        if name == "ls":
            return subprocess.CompletedProcess(command, 0, json.dumps(self.ls()), "")
        if name != "import":
            return subprocess.CompletedProcess(command, 0, "", "")
        self.imports.append(list(command))
        if self.behaviour is not None:
            result = self.behaviour(len(self.imports), command)
            if result is not None:
                return result
        source = Path(command[2])
        target = self.root / command[command.index("--user-repo") + 1] / source.name
        if "--dry-run" not in command:
            target.parent.mkdir(parents=True, exist_ok=True)
            if "--hard-link" in command:
                os.link(source, target)
            elif "--symbolic-link" in command:
                target.symlink_to(source)
            else:
                shutil.copyfile(source, target)
        return subprocess.CompletedProcess(command, 0, "done", "")

    def ls(self) -> list[dict]:
        return [
            {
                "modelKey": path.stem,
                "path": path.relative_to(self.root).as_posix(),
                "vision": any(path.parent.glob("mmproj-*.gguf")),
                "type": "llm",
            }
            for path in self.root.rglob("*.gguf")
            if TRANSACTIONS not in path.relative_to(self.root).parts
            and not path.name.startswith("mmproj-")
        ]


def use_lms_cli(monkeypatch, config, fake):
    """Run ``fake`` as lms, with LM Studio set to use StudioLink's folder."""
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


@pytest.fixture
def fake_lmstudio() -> FakeLMStudio:
    return FakeLMStudio()


@pytest.fixture
def make_syncer(make_config, fake_lmstudio):
    from studiolink.state import StateStore
    from studiolink.syncer import Syncer

    def _make(config: StudioLinkConfig | None = None):
        cfg = config or make_config()
        fake_lmstudio.config = cfg
        syncer = Syncer(cfg, fake_lmstudio, StateStore(cfg.state_file))
        return syncer, cfg, fake_lmstudio

    return _make


@pytest.fixture
def library(make_config):
    config = make_config()
    adapter = FakeLMStudio(config)
    from studiolink.service import StudioLinkService

    service = StudioLinkService(config=config, lmstudio=adapter)
    manifest = write_manifest(config)
    blob = write_blob(config, DIGEST_A)
    return config, service, adapter, manifest, blob
