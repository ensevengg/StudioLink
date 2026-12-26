import json
import os
import subprocess
from pathlib import Path

import pytest

import studiolink.lmstudio_adapter as adapter_module
from studiolink.lmstudio_adapter import LMStudioAdapter, LMStudioError
from studiolink.models import LinkMode


def test_os_error_has_actionable_cli_message(make_config, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("missing lms binary")

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(LMStudioError, match="missing lms binary"):
        LMStudioAdapter(make_config()).get_version()


def test_import_failure_includes_stdout(make_config, monkeypatch):
    def failure(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, args[0], output="Target file already exists", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", failure)
    config = make_config()
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )
    with pytest.raises(LMStudioError, match="Target file already exists"):
        LMStudioAdapter(config).import_model(
            "model.gguf", user_repo="ollama/test", link_mode=LinkMode.HARD_LINK
        )


@pytest.mark.parametrize("mode", list(LinkMode))
def test_import_command_preserves_requested_mode(make_config, monkeypatch, mode):
    config = make_config()
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )
    commands = []

    def run(command, **kwargs):
        commands.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    # The stub creates nothing, so the staged import is then rejected.
    with pytest.raises(LMStudioError, match="invalid"):
        LMStudioAdapter(config).import_model(
            "a model.gguf", user_repo="ollama/test", link_mode=mode
        )
    command, options = commands[0]
    assert command[:2] == [str(config.lms_exe), "import"]
    assert Path(command[2]).name == "a model.gguf"
    assert command[3:5] == ["--yes", "--user-repo"]
    assert command[5].startswith(".studiolink-transactions/import-")
    assert command[6:] == [mode.lms_flag]
    # Only a copy moves data; a link import is as quick as a probe.
    expected = (
        adapter_module.IMPORT_TIMEOUT
        if mode is LinkMode.COPY
        else adapter_module.DEFAULT_TIMEOUT
    )
    assert options["timeout"] == expected


def test_mismatched_directory_refused_before_import(make_config, monkeypatch, tmp_path):
    config = make_config()
    monkeypatch.setattr(
        adapter_module, "lmstudio_models_directory", lambda home: tmp_path / "elsewhere"
    )

    def must_not_run(*args, **kwargs):
        pytest.fail("must not import into the wrong directory")

    monkeypatch.setattr(subprocess, "run", must_not_run)
    with pytest.raises(LMStudioError, match="models directory differs"):
        LMStudioAdapter(config).import_model(
            "model.gguf", user_repo="ollama/test", link_mode=LinkMode.COPY
        )


def test_list_models_parses_json_inventory(make_config, monkeypatch):
    config = make_config()
    adapter = LMStudioAdapter(config)
    payload = [
        {
            "type": "llm",
            "modelKey": "mmproj-pair",
            "path": "ollama/llava/llava-deadbeef.gguf",
            "vision": True,
        }
    ]

    monkeypatch.setattr(
        adapter,
        "_run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, json.dumps(payload), ""
        ),
    )

    inventory = adapter.list_models()

    assert len(inventory) == 1
    assert inventory[0].path == "ollama/llava/llava-deadbeef.gguf"
    assert inventory[0].vision is True


def test_list_models_rejects_invalid_json(make_config, monkeypatch):
    adapter = LMStudioAdapter(make_config())
    monkeypatch.setattr(
        adapter,
        "_run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "nope", ""),
    )

    with pytest.raises(LMStudioError, match="invalid model inventory JSON"):
        adapter.list_models()


def test_import_wraps_os_execution_error(make_config, monkeypatch):
    config = make_config()
    adapter = LMStudioAdapter(config)
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )

    def missing_executable(*args, **kwargs):
        raise FileNotFoundError("lms is missing")

    monkeypatch.setattr(
        "studiolink.lmstudio_adapter.subprocess.run", missing_executable
    )

    with pytest.raises(LMStudioError, match="Could not run LM Studio CLI"):
        adapter.import_model(
            "model.gguf",
            user_repo="ollama/model",
            link_mode=LinkMode.COPY,
        )


@pytest.mark.parametrize("mode", [LinkMode.HARD_LINK, LinkMode.SYMBOLIC_LINK])
def test_refused_symlink_from_lms_mentions_developer_mode(
    make_config, monkeypatch, mode
):
    def refused(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, stderr="Error: EPERM")

    monkeypatch.setattr(subprocess, "run", refused)
    config = make_config()
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )
    with pytest.raises(LMStudioError) as caught:
        LMStudioAdapter(config).import_model(
            "model.gguf", user_repo="ollama/test", link_mode=mode
        )
    # Elsewhere EPERM has other causes, so lms's own words are kept.
    explained = os.name == "nt" and mode is LinkMode.SYMBOLIC_LINK
    assert ("Developer Mode" in str(caught.value)) == explained
    assert "EPERM" in str(caught.value)


def test_import_is_published_under_the_requested_name(make_config, monkeypatch):
    config = make_config()
    monkeypatch.setattr(
        adapter_module,
        "lmstudio_models_directory",
        lambda home: config.lmstudio_models_dir,
    )

    def run(command, **kwargs):
        # Like lms, keep the source's own name.
        folder = config.lmstudio_models_dir / command[command.index("--user-repo") + 1]
        os.link(command[2], folder / Path(command[2]).name)
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    adapter = LMStudioAdapter(config)
    # The first import runs lms, the second is linked directly.
    for name in ("first", "second"):
        blob = config.lmstudio_models_dir.parent / name
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"GGUF" + name.encode())
        adapter.import_model(
            str(blob),
            user_repo="ollama/test",
            link_mode=LinkMode.HARD_LINK,
            filename=f"{name}.gguf",
        )
        folder = config.lmstudio_models_dir / "ollama" / "test"
        assert (folder / f"{name}.gguf").samefile(blob)
        assert not (folder / name).exists()
