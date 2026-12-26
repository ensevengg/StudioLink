"""Link-mode imports after the first one link directly instead of launching lms."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import write_blob, write_manifest

import studiolink.lmstudio_adapter as adapter_module
from studiolink.files import link_target
from studiolink.lmstudio_adapter import LMStudioAdapter
from studiolink.models import LinkMode
from studiolink.service import StudioLinkService
from studiolink.transactions import TRANSACTIONS

LINK_MODES = [LinkMode.HARD_LINK, LinkMode.SYMBOLIC_LINK]
_real_run = subprocess.run


def fake_lms(lms_root: Path, imports: list[list[str]], *, behaviour=None):
    """A subprocess.run stand-in that behaves like ``lms`` writing to lms_root."""

    def run(command, **kwargs):
        args = list(command[1:])
        if args[:1] == ["ls"]:
            inventory = []
            for path in lms_root.rglob("*.gguf"):
                relative = path.relative_to(lms_root)
                if TRANSACTIONS in relative.parts or path.name.startswith("mmproj-"):
                    continue
                inventory.append(
                    {
                        "modelKey": path.stem,
                        "path": relative.as_posix(),
                        "vision": any(path.parent.glob("mmproj-*.gguf")),
                        "type": "llm",
                    }
                )
            return subprocess.CompletedProcess(command, 0, json.dumps(inventory), "")
        if args[:1] != ["import"]:
            return subprocess.CompletedProcess(command, 0, "", "")
        imports.append(list(command))
        if behaviour is not None:
            result = behaviour(len(imports), command)
            if result is not None:
                return result
        source = Path(args[1])
        target = lms_root / args[args.index("--user-repo") + 1] / source.name
        if "--dry-run" not in args:
            target.parent.mkdir(parents=True, exist_ok=True)
            if "--hard-link" in args:
                os.link(source, target)
            elif "--symbolic-link" in args:
                target.symlink_to(source)
            else:
                shutil.copyfile(source, target)
        return subprocess.CompletedProcess(command, 0, "done", "")

    return run


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A throwaway home, so reading what lms reads never touches the real one."""
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))
    return path


@pytest.fixture
def setup(make_config, monkeypatch, home):
    def _setup(count=3, *, lms_root=None, behaviour=None, settings_dir=None):
        config = make_config()
        monkeypatch.setattr(
            adapter_module,
            "lmstudio_models_directory",
            lambda home: settings_dir or config.lmstudio_models_dir,
        )
        imports: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            fake_lms(
                lms_root or config.lmstudio_models_dir, imports, behaviour=behaviour
            ),
        )
        for index in range(count):
            digest = "sha256:" + f"{index:x}" * 64
            write_manifest(config, repository=f"model{index}", digest=digest)
            write_blob(config, digest)
        service = StudioLinkService(config=config, lmstudio=LMStudioAdapter(config))
        return config, service, imports

    return _setup


def published(config) -> list[Path]:
    return sorted(
        path
        for path in config.lmstudio_models_dir.rglob("*.gguf")
        if TRANSACTIONS not in path.parts
    )


def transaction_entries(config) -> list[Path]:
    root = config.lmstudio_models_dir / TRANSACTIONS
    return list(root.iterdir()) if root.exists() else []


@pytest.mark.parametrize("mode", LINK_MODES)
def test_link_imports_launch_lms_once(setup, mode):
    config, service, imports = setup(4)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["synced"] * 4
    assert len(imports) == 1
    targets = published(config)
    assert len(targets) == 4
    for target in targets:
        assert target.is_symlink() == (mode is LinkMode.SYMBOLIC_LINK)
        alias = config.import_staging_dir / target.name
        assert target.samefile(alias)
        if mode is LinkMode.SYMBOLIC_LINK:
            # Like lms: a link to the absolute path it was given.
            assert link_target(target) == alias.absolute()
    assert all(result.message.startswith("Imported model to") for result in results)
    assert not transaction_entries(config)
    # Records stay in the 0.3.0 format: direct imports store no command.
    payload = json.loads(config.state_file.read_text(encoding="utf-8"))
    commands = [
        record["artifacts"][0]["import_command"]
        for record in payload["sync_records"].values()
    ]
    assert sum(1 for command in commands if command) == 1
    assert commands.count([]) == 3


def test_copy_launches_lms_per_import(setup):
    config, service, imports = setup(3)
    results = service.sync(sync_all=True, link_mode=LinkMode.COPY)
    assert [result.status for result in results] == ["synced"] * 3
    assert len(imports) == 3


def test_dry_run_never_verifies_a_mode(setup):
    config, service, imports = setup(3)
    service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK, dry_run=True)
    adapter = service.lmstudio
    assert isinstance(adapter, LMStudioAdapter)
    alias = config.import_staging_dir / "x.gguf"
    for _ in range(2):
        adapter.import_model(
            str(alias), user_repo="ollama/x", link_mode=LinkMode.HARD_LINK, dry_run=True
        )
    assert not adapter._verified_link_modes
    assert len(imports) == 2


@pytest.mark.parametrize("mode", LINK_MODES)
def test_failed_first_import_does_not_enable_direct_links(setup, mode):
    def fail_first(count, command):
        if count == 1:
            raise subprocess.CalledProcessError(1, command, stderr="boom")

    config, service, imports = setup(3, behaviour=fail_first)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["error", "synced", "synced"]
    assert "boom" in results[0].message
    # The second import proves the folder; only the third links directly.
    assert len(imports) == 2


@pytest.mark.parametrize("mode", LINK_MODES)
def test_invalid_first_import_does_not_enable_direct_links(setup, mode):
    def write_nothing(count, command):
        if count == 1:
            return subprocess.CompletedProcess(command, 0, "", "")

    config, service, imports = setup(3, behaviour=write_nothing)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["error", "synced", "synced"]
    assert "invalid" in results[0].message
    assert len(imports) == 2


@pytest.mark.parametrize("mode", LINK_MODES)
def test_lms_writing_elsewhere_never_enables_direct_links(setup, tmp_path, mode):
    # lms found a relocated LM Studio home that StudioLink's settings check
    # cannot see: every import must keep failing, none may be linked directly.
    elsewhere = tmp_path / "relocated" / "models"
    config, service, imports = setup(3, lms_root=elsewhere)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["error"] * 3
    assert all("invalid" in result.message for result in results)
    assert len(imports) == 3
    assert not published(config)
    assert not transaction_entries(config)


@pytest.mark.parametrize("mode", LINK_MODES)
def test_folder_change_mid_sync_is_still_refused(setup, monkeypatch, tmp_path, mode):
    config, service, imports = setup(3)
    calls = []

    def moved_after_first(home):
        calls.append(home)
        if len(calls) == 1:
            return config.lmstudio_models_dir
        return tmp_path / "moved"

    monkeypatch.setattr(adapter_module, "lmstudio_models_directory", moved_after_first)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["synced", "error", "error"]
    assert all("models directory differs" in r.message for r in results[1:])
    assert len(imports) == 1
    assert len(published(config)) == 1


@pytest.mark.parametrize("mode", LINK_MODES)
def test_direct_link_failure_falls_back_to_lms(setup, monkeypatch, mode):
    config, service, imports = setup(3)
    inside_lms: list[bool] = []
    attempts: list[Path] = []
    real_link, real_symlink = os.link, Path.symlink_to

    def failing(target):
        if TRANSACTIONS in Path(target).parts and not inside_lms:
            attempts.append(Path(target))
            raise OSError(errno.EIO, "simulated link failure")

    def link(source, target, **kwargs):
        failing(target)
        return real_link(source, target, **kwargs)

    def symlink_to(self, target, *args, **kwargs):
        failing(self)
        return real_symlink(self, target, *args, **kwargs)

    lms = fake_lms(config.lmstudio_models_dir, imports)

    def run(command, **kwargs):
        inside_lms.append(True)
        try:
            return lms(command, **kwargs)
        finally:
            inside_lms.pop()

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(Path, "symlink_to", symlink_to)
    monkeypatch.setattr(subprocess, "run", run)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["synced"] * 3
    assert len(attempts) == 2
    assert len(imports) == 3
    assert len(published(config)) == 3
    assert not transaction_entries(config)


def test_verified_symlink_mode_does_not_verify_hard_links(setup):
    config, service, imports = setup(2)
    adapter = service.lmstudio
    assert isinstance(adapter, LMStudioAdapter)
    aliases = []
    for index, path in enumerate(sorted(config.ollama_blobs_dir.iterdir())):
        alias = config.import_staging_dir / f"m{index}.gguf"
        alias.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, alias)
        aliases.append(alias)
    adapter.import_model(
        str(aliases[0]), user_repo="ollama/a", link_mode=LinkMode.SYMBOLIC_LINK
    )
    assert set(adapter._verified_link_modes) == {LinkMode.SYMBOLIC_LINK}
    adapter.import_model(
        str(aliases[1]), user_repo="ollama/b", link_mode=LinkMode.HARD_LINK
    )
    assert len(imports) == 2
    assert set(adapter._verified_link_modes) == set(LINK_MODES)


@pytest.mark.parametrize("mode", LINK_MODES)
def test_existing_destination_is_still_refused(setup, mode):
    config, service, imports = setup(1)
    adapter = service.lmstudio
    assert isinstance(adapter, LMStudioAdapter)
    blob = next(config.ollama_blobs_dir.iterdir())
    first = config.import_staging_dir / "first.gguf"
    second = config.import_staging_dir / "second.gguf"
    first.parent.mkdir(parents=True)
    os.link(blob, first)
    os.link(blob, second)
    adapter.import_model(str(first), user_repo="ollama/a", link_mode=mode)
    target = config.lmstudio_models_dir / "ollama/b" / second.name
    target.parent.mkdir(parents=True)
    target.write_bytes(b"user data")
    with pytest.raises(adapter_module.LMStudioError, match="already exists"):
        adapter.import_model(str(second), user_repo="ollama/b", link_mode=mode)
    assert target.read_bytes() == b"user data"
    assert len(imports) == 1
    assert not transaction_entries(config)


@pytest.mark.parametrize("mode", LINK_MODES)
def test_projector_bundles_link_directly(setup, mode):
    config, service, imports = setup(0)
    for index in range(3):
        model, projector = ("sha256:" + f"{index:x}{c}" * 32 for c in "ab")
        write_manifest(
            config,
            repository=f"llava{index}",
            content={
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": model,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": projector,
                    },
                ]
            },
        )
        write_blob(config, model)
        write_blob(config, projector)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["synced"] * 3
    assert len(imports) == 1
    targets = published(config)
    assert len(targets) == 6
    assert sum(path.name.startswith("mmproj-") for path in targets) == 3
    assert all(status.synced for status in service.status())


@pytest.mark.parametrize("mode", LINK_MODES)
def test_lms_writing_a_sidecar_keeps_using_lms(setup, mode):
    # A future lms that writes metadata beside the link does more than we would.
    def sidecar(count, command):
        repo = command[command.index("--user-repo") + 1]
        (config.lmstudio_models_dir / repo / "model.json").write_text("{}")

    config, service, imports = setup(3, behaviour=sidecar)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["synced"] * 3
    assert len(imports) == 3
    assert len(published(config)) == 3


def test_lms_writing_other_link_text_keeps_using_lms(setup):
    # Same file, but not the text symlink_to(source) writes.
    def relative_link(count, command):
        source = Path(command[2])
        repo = command[command.index("--user-repo") + 1]
        target = config.lmstudio_models_dir / repo / source.name
        target.symlink_to(os.path.relpath(source, target.parent))
        return subprocess.CompletedProcess(command, 0, "done", "")

    config, service, imports = setup(3, behaviour=relative_link)
    results = service.sync(sync_all=True, link_mode=LinkMode.SYMBOLIC_LINK)
    assert [result.status for result in results] == ["synced"] * 3
    assert len(imports) == 3


@pytest.mark.parametrize("mode", LINK_MODES)
@pytest.mark.parametrize(
    "change",
    ["home pointer", "cache home", "settings", "pointer written by lms"],
)
def test_lms_home_change_proves_the_folder_again(
    setup, monkeypatch, home, mode, change
):
    # lms finds its home itself (findLMStudioHome); a change after the proof
    # sends the next import back through lms, which proves the folder again.
    def first_lms_writes_pointer(count, command):
        if count == 1 and change == "pointer written by lms":
            (home / ".lmstudio-home-pointer").write_text(str(home / ".lmstudio"))

    config, service, imports = setup(4, behaviour=first_lms_writes_pointer)
    publish = adapter_module.publish_import
    published_count = []

    def publish_then_change(staged, target):
        publish(staged, target)
        published_count.append(target)
        if len(published_count) == 1:
            if change == "home pointer":
                (home / ".lmstudio-home-pointer").write_text(str(home / "moved"))
            elif change == "cache home":
                (home / ".cache" / "lm-studio").mkdir(parents=True)
            elif change == "settings":
                (home / ".lmstudio").mkdir()
                (home / ".lmstudio" / "settings.json").write_text("{}")

    monkeypatch.setattr(adapter_module, "publish_import", publish_then_change)
    results = service.sync(sync_all=True, link_mode=mode)
    assert [result.status for result in results] == ["synced"] * 4
    assert len(imports) == 2


def test_damaged_home_pointer_does_not_break_a_sync(setup, home):
    (home / ".lmstudio-home-pointer").write_bytes(b"bad\0path")
    config, service, imports = setup(3)
    results = service.sync(sync_all=True, link_mode=LinkMode.HARD_LINK)
    assert [result.status for result in results] == ["synced"] * 3
    assert len(imports) == 1


KILLED_SYNC = """
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import studiolink.lmstudio_adapter as adapter_module
from studiolink.config import StudioLinkConfig
from studiolink.lmstudio_adapter import LMStudioAdapter
from studiolink.models import LinkMode
from studiolink.service import StudioLinkService
from test_direct_link_imports import fake_lms

config = StudioLinkConfig(**{k: Path(v) for k, v in zip(sys.argv[3::2], sys.argv[4::2])})
adapter_module.lmstudio_models_directory = lambda home: config.lmstudio_models_dir
subprocess.run = fake_lms(config.lmstudio_models_dir, [])
publish = adapter_module.publish_import
published = []

def publish_then_die(staged, target):
    if len(published) == 2:
        os._exit(19)
    published.append(target)
    publish(staged, target)

adapter_module.publish_import = publish_then_die
StudioLinkService(config=config, lmstudio=LMStudioAdapter(config)).sync(
    sync_all=True, link_mode=LinkMode(sys.argv[2])
)
"""


@pytest.mark.parametrize("mode", LINK_MODES)
def test_sync_killed_during_direct_link_is_recovered(setup, mode, tmp_path):
    if mode is LinkMode.SYMBOLIC_LINK:
        # A refusal in the child process would not count as a reason to skip.
        (tmp_path / "probe").symlink_to("target")
    config, service, imports = setup(5)
    fields = [
        "ollama_exe",
        "lms_exe",
        "ollama_models_dir",
        "ollama_manifests_dir",
        "ollama_blobs_dir",
        "lmstudio_models_dir",
        "state_dir",
        "state_file",
        "import_staging_dir",
    ]
    arguments = [item for f in fields for item in (f, str(getattr(config, f)))]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")]
    )
    result = _real_run(
        [
            sys.executable,
            "-c",
            KILLED_SYNC,
            str(Path(__file__).resolve().parent),
            mode.value,
            *arguments,
        ],
        env=env,
        timeout=60,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 19, result.stderr
    # Killed while the third import sat in its transaction directory.
    assert len(published(config)) == 2
    assert len(transaction_entries(config)) == 1
    results = service.sync(sync_all=True, link_mode=mode)
    assert all(result.status in ("synced", "skipped") for result in results)
    assert sum(result.status == "synced" for result in results) == 3
    assert len(imports) == 1
    assert len(published(config)) == 5
    assert not transaction_entries(config)
    assert all(status.synced for status in service.status())
