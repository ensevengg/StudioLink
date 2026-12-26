"""Seeded random syncs: direct links must end exactly like always running lms."""

from __future__ import annotations

import errno
import json
import os
import random
import re
import subprocess
from pathlib import Path, PurePath, PureWindowsPath

import pytest
from conftest import write_blob, write_manifest
from test_direct_link_imports import LINK_MODES, fake_lms

import studiolink.lmstudio_adapter as adapter_module
from studiolink.config import StudioLinkConfig
from studiolink.files import destination_path, link_target
from studiolink.lmstudio_adapter import LMStudioAdapter
from studiolink.models import model_artifacts
from studiolink.service import StudioLinkService
from studiolink.transactions import TRANSACTIONS

SEEDS = range(24)
# Captured before any test patches them.
_link, _symlink_to = os.link, Path.symlink_to


def plan(seed: int) -> dict:
    rng = random.Random(seed)

    def digest() -> str:
        return f"sha256:{rng.getrandbits(256):064x}"

    def some(chance: float) -> set[int]:
        return {i for i in range(count) if rng.random() < chance}

    count = rng.randint(2, 5)
    models = [
        [digest()] + ([digest()] if rng.random() < 0.35 else []) for _ in range(count)
    ]
    rounds = []
    for _ in range(rng.randint(2, 3)):
        rounds.append(
            {
                "mode": rng.choice(LINK_MODES),
                "repull": {i: [digest() for _ in models[i]] for i in sorted(some(0.3))},
                "delete": some(0.2),
                "lose_state": rng.random() < 0.25,
                "link_fails": some(0.3),
            }
        )
    return {"models": models, "foreign": some(0.2), "rounds": rounds}


def put_model(config: StudioLinkConfig, index: int, digests: list[str]) -> None:
    roles = ["model", "projector"]
    write_manifest(
        config,
        repository=f"rnd{index}x",
        content={
            "layers": [
                {"mediaType": f"application/vnd.ollama.image.{role}", "digest": d}
                for role, d in zip(roles, digests)
            ]
        },
    )
    for d in digests:
        write_blob(config, d)


def place_foreign_files(config, service, indexes: set[int]) -> None:
    """User files already at the paths StudioLink is about to import to."""
    for model in service.scan():
        if int(model.repository[3:-1]) in indexes:
            name = model.artifact_import_filename(model_artifacts(model)[0])
            foreign = destination_path(
                config.lmstudio_models_dir, model.import_user_repo, name
            )
            foreign.parent.mkdir(parents=True, exist_ok=True)
            foreign.write_bytes(b"user file")


def neutral(message: str, root: PurePath) -> str:
    """A message without the run's own folder or random transaction names."""
    # OSError quotes paths with repr, which doubles Windows backslashes.
    for spelling in (repr(str(root))[1:-1], str(root)):
        message = message.replace(spelling, "<root>")
    return re.sub(r"import-\w+", "import-*", message)


def run_plan(
    root: Path, scenario: dict, monkeypatch, *, direct: bool
) -> tuple[dict, int]:
    root.mkdir()
    state = root / "studiolink"
    models_dir = root / "ollama"
    config = StudioLinkConfig(
        ollama_exe=root / "ollama.exe",
        lms_exe=root / "lms.exe",
        ollama_models_dir=models_dir,
        ollama_manifests_dir=models_dir / "manifests",
        ollama_blobs_dir=models_dir / "blobs",
        lmstudio_models_dir=root / "lmstudio",
        state_dir=state,
        state_file=state / "state.json",
        import_staging_dir=state / "imports",
    )
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )
    adapter = LMStudioAdapter(config)
    if not direct:
        monkeypatch.setattr(adapter, "_link_directly", lambda *args: False)
    service = StudioLinkService(config=config, lmstudio=adapter)
    link_fails: set[str] = set()
    launches: list[list[str]] = []
    lms = fake_lms(config.lmstudio_models_dir, launches)

    def run(command, **kwargs):
        try:
            return lms(command, **kwargs)
        except OSError as exc:  # lms reports a failed link and exits 1.
            raise subprocess.CalledProcessError(1, command, stderr=str(exc)) from exc

    monkeypatch.setattr(subprocess, "run", run)

    def refused(target) -> bool:
        # The filesystem refuses these links, whoever makes them.
        path = Path(target)
        return TRANSACTIONS in path.parts and any(n in path.name for n in link_fails)

    def link(source, target, **kwargs):
        if refused(target):
            raise OSError(errno.EPERM, "link refused", str(target))
        return _link(source, target, **kwargs)

    def symlink_to(self, target, *args, **kwargs):
        if refused(self):
            raise OSError(errno.EPERM, "link refused", str(self))
        return _symlink_to(self, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(Path, "symlink_to", symlink_to)

    for index, digests in enumerate(scenario["models"]):
        put_model(config, index, digests)

    outcome: dict = {"results": []}
    transactions = config.lmstudio_models_dir / TRANSACTIONS
    for step in scenario["rounds"]:
        for index, digests in step["repull"].items():
            put_model(config, index, digests)
        for path in list(config.lmstudio_models_dir.rglob("*.gguf")):
            if any(f"rnd{i}x-" in path.name for i in step["delete"]):
                path.unlink()
        if step["lose_state"]:
            config.state_file.unlink(missing_ok=True)
        if step is scenario["rounds"][0]:
            place_foreign_files(config, service, scenario["foreign"])
        link_fails.clear()
        link_fails.update(f"rnd{i}x-" for i in step["link_fails"])
        results = service.sync(sync_all=True, link_mode=step["mode"])
        outcome["results"].append(
            [
                (
                    r.model.canonical_name,
                    r.status,
                    neutral(r.message, root),
                )
                for r in results
            ]
        )

    blobs = sorted(config.ollama_blobs_dir.iterdir())
    files = []
    for path in sorted(config.lmstudio_models_dir.rglob("*")):
        if TRANSACTIONS in path.parts or (path.is_dir() and not path.is_symlink()):
            continue
        same = [b.name for b in blobs if path.exists() and path.samefile(b)]
        # Where a link points, and whether its text is absolute as lms writes.
        target = (
            (
                link_target(path).relative_to(root).as_posix(),
                os.path.isabs(os.readlink(path)),
            )
            if path.is_symlink()
            else None
        )
        files.append(
            (path.relative_to(root).as_posix(), path.is_symlink(), target, same)
        )
    outcome["files"] = files
    records = (
        json.loads(config.state_file.read_text()).get("sync_records", {})
        if config.state_file.exists()
        else {}
    )
    for record in records.values():
        for key in ("imported_at", "import_command", "imported_identity"):
            record.pop(key, None)
        for artifact in record.get("artifacts", []):
            artifact.pop("import_command", None)
            artifact.pop("imported_identity", None)
    outcome["records"] = json.loads(
        json.dumps(records).replace(json.dumps(str(root))[1:-1], "<root>")
    )
    outcome["transactions"] = sorted(p.name for p in transactions.glob("*/*"))
    return outcome, len(launches)


def test_neutral_messages_hide_windows_paths():
    root = PureWindowsPath(r"C:\Temp\lms")
    error = OSError(errno.EPERM, "refused", str(root / "import-ab1" / "x.gguf"))
    assert neutral(f"{root} {error}", root) == (
        "<root> [Errno 1] refused: '<root>\\\\import-*\\\\x.gguf'"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_direct_links_match_always_running_lms(tmp_path, monkeypatch, seed):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    scenario = plan(seed)
    reference, lms_launches = run_plan(
        tmp_path / "lms", scenario, monkeypatch, direct=False
    )
    direct, direct_launches = run_plan(
        tmp_path / "direct", scenario, monkeypatch, direct=True
    )
    assert direct == reference, f"seed={seed} scenario={scenario}"
    assert direct_launches <= lms_launches, f"seed={seed}"
    print(
        f"seed={seed} lms launches: always-lms {lms_launches}, direct {direct_launches}"
    )
