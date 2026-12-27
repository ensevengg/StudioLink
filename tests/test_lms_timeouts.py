"""A hung lms costs one timeout per command and run, not one per model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from conftest import (
    LINK_MODES,
    FakeLmsCli,
    use_lms_cli,
    write_blob,
    write_manifest,
)

import studiolink.lmstudio_adapter as adapter_module
from studiolink.lmstudio_adapter import (
    LMStudioAdapter,
    LMStudioError,
    LMStudioTimeoutError,
)
from studiolink.models import LinkMode
from studiolink.ollama_adapter import OllamaAdapter
from studiolink.service import StudioLinkService
from studiolink.state import StateStore
from studiolink.transactions import TRANSACTIONS


@pytest.fixture
def lms(make_config, monkeypatch, tmp_path):
    config = make_config()
    config.lmstudio_models_dir.mkdir(parents=True)
    fake = use_lms_cli(monkeypatch, config, FakeLmsCli(config.lmstudio_models_dir))
    sources = tmp_path / "sources"
    sources.mkdir()
    return config, fake, sources


def source(sources: Path, index: int) -> str:
    path = sources / f"model{index}.gguf"
    path.write_bytes(b"GGUF" + bytes([index]) * 8)
    return str(path)


def import_one(adapter, sources, index, mode):
    return adapter.import_model(
        source(sources, index), user_repo=f"ollama/m{index}", link_mode=mode
    )


def leftovers(config) -> list[Path]:
    return list((config.lmstudio_models_dir / TRANSACTIONS).iterdir())


@pytest.mark.parametrize(
    ("mode", "timeout"),
    [
        (LinkMode.HARD_LINK, 60),
        (LinkMode.SYMBOLIC_LINK, 60),
        (LinkMode.COPY, 3600),
    ],
)
def test_timeout_used_per_mode(lms, mode, timeout):
    config, fake, sources = lms
    adapter = LMStudioAdapter(config)
    import_one(adapter, sources, 0, mode)
    adapter.list_models()
    assert fake.launches == [("import", timeout), ("ls", 60)]


@pytest.mark.parametrize("mode", LINK_MODES)
def test_link_import_after_a_timeout_launches_nothing(lms, mode):
    config, fake, sources = lms
    fake.hang.add("import")
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError, match="timed out after 60s"):
        import_one(adapter, sources, 0, mode)
    for index in (1, 2):
        with pytest.raises(LMStudioError) as caught:
            import_one(adapter, sources, index, mode)
        assert not isinstance(caught.value, LMStudioTimeoutError)
        message = str(caught.value)
        assert "already timed out during this run" in message
        assert "not tried again" in message
        assert "LM Studio command timed out after 60s" in message
    assert fake.count("import") == 1
    assert leftovers(config) == []
    assert not (config.lmstudio_models_dir / "ollama").exists()


def test_hard_link_timeout_also_skips_symbolic_link_imports(lms):
    # Both are the same lms command; the flag does not make lms responsive.
    config, fake, sources = lms
    fake.hang.add("import")
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError):
        import_one(adapter, sources, 0, LinkMode.HARD_LINK)
    with pytest.raises(LMStudioError, match="not tried again"):
        import_one(adapter, sources, 1, LinkMode.SYMBOLIC_LINK)
    assert fake.count("import") == 1


def test_list_timeout_is_remembered(lms):
    config, fake, _ = lms
    fake.hang.add("ls")
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError):
        adapter.list_models()
    with pytest.raises(LMStudioError, match="lms ls already timed out"):
        adapter.list_models()
    assert fake.count("ls") == 1


def test_hung_ls_does_not_block_imports(lms):
    config, fake, sources = lms
    fake.hang.add("ls")
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError):
        adapter.list_models()
    import_one(adapter, sources, 0, LinkMode.HARD_LINK)
    assert fake.count("import") == 1


def test_hung_import_does_not_block_ls(lms):
    config, fake, sources = lms
    fake.hang.add("import")
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError):
        import_one(adapter, sources, 0, LinkMode.HARD_LINK)
    assert adapter.list_models() == ()
    assert fake.count("ls") == 1


def test_copy_imports_keep_trying(lms):
    config, fake, sources = lms
    fake.hang.add("import")
    adapter = LMStudioAdapter(config)
    for index in range(3):
        with pytest.raises(LMStudioTimeoutError, match="after 3600s"):
            import_one(adapter, sources, index, LinkMode.COPY)
    assert fake.count("import") == 3
    # A slow copy says nothing about a link import either.
    with pytest.raises(LMStudioTimeoutError, match="after 60s"):
        import_one(adapter, sources, 3, LinkMode.HARD_LINK)
    assert fake.count("import") == 4
    assert leftovers(config) == []


def test_link_timeout_does_not_stop_copy_imports(lms):
    config, fake, sources = lms
    fake.hang.add("import")
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError):
        import_one(adapter, sources, 0, LinkMode.HARD_LINK)
    fake.hang.clear()
    import_one(adapter, sources, 1, LinkMode.COPY)
    assert fake.count("import") == 2


@pytest.mark.parametrize("failure", ["exit", "missing"])
def test_other_failures_are_not_remembered(lms, failure):
    config, fake, sources = lms
    if failure == "exit":
        fake.fail.update({"import", "ls"})
    else:
        fake.missing = True
    adapter = LMStudioAdapter(config)
    for index in range(2):
        with pytest.raises(LMStudioError) as caught:
            import_one(adapter, sources, index, LinkMode.HARD_LINK)
        assert "not tried again" not in str(caught.value)
        with pytest.raises(LMStudioError) as caught:
            adapter.list_models()
        assert "not tried again" not in str(caught.value)
    assert fake.count("import") == 2
    assert fake.count("ls") == 2
    fake.fail.clear()
    fake.missing = False
    import_one(adapter, sources, 2, LinkMode.HARD_LINK)
    assert fake.count("import") == 3


def test_new_adapter_tries_again(lms):
    config, fake, sources = lms
    fake.hang.update({"import", "ls"})
    adapter = LMStudioAdapter(config)
    with pytest.raises(LMStudioTimeoutError):
        import_one(adapter, sources, 0, LinkMode.HARD_LINK)
    with pytest.raises(LMStudioTimeoutError):
        adapter.list_models()
    fake.hang.clear()
    fresh = LMStudioAdapter(config)
    import_one(fresh, sources, 1, LinkMode.HARD_LINK)
    fresh.list_models()
    assert fake.count("import") == 2
    assert fake.count("ls") == 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX script as lms")
def test_timed_out_lms_is_killed(make_config, monkeypatch, tmp_path):
    pid_file = tmp_path / "pid"
    script = tmp_path / "lms"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    script.chmod(0o755)
    monkeypatch.setattr(adapter_module, "DEFAULT_TIMEOUT", 1)
    adapter = LMStudioAdapter(make_config(lms_exe=script))
    with pytest.raises(LMStudioTimeoutError, match="after 1s"):
        adapter.list_models()
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # killed and reaped, not left running


DIGESTS = ["sha256:" + letter * 64 for letter in "abcd"]


def several_models(config):
    for index, digest in enumerate(DIGESTS):
        write_manifest(config, repository=f"model{index}", digest=digest)
        write_blob(config, digest)


def library_files(config) -> list[str]:
    return sorted(
        path.relative_to(config.lmstudio_models_dir).as_posix()
        for path in config.lmstudio_models_dir.rglob("*")
    )


@pytest.mark.parametrize("mode", LINK_MODES)
def test_sync_with_hung_import_fails_each_model_after_one_launch(lms, mode):
    config, fake, _ = lms
    several_models(config)
    fake.hang.add("import")
    service = StudioLinkService(
        config=config, ollama=OllamaAdapter(config), lmstudio=LMStudioAdapter(config)
    )

    results = service.sync(sync_all=True, link_mode=mode)

    assert [r.status for r in results] == ["error"] * len(DIGESTS)
    assert "timed out after 60s" in results[0].message
    for result in results[1:]:
        assert "not tried again" in result.message
        assert "timed out after 60s" in result.message
    assert fake.count("import") == 1
    # No records, no imports, aliases and transactions cleaned up.
    assert StateStore(config.state_file).get_all_records() == {}
    assert library_files(config) == [TRANSACTIONS]
    staging = config.import_staging_dir
    assert not staging.exists() or list(staging.rglob("*.gguf")) == []

    # The next run (a new adapter) asks lms again and syncs everything.
    fake.hang.clear()
    service = StudioLinkService(
        config=config, ollama=OllamaAdapter(config), lmstudio=LMStudioAdapter(config)
    )
    results = service.sync(sync_all=True, link_mode=mode)
    assert [r.status for r in results] == ["synced"] * len(DIGESTS)
    assert fake.count("import") == 2  # lms was asked again, then linked directly
    assert len(StateStore(config.state_file).get_all_records()) == len(DIGESTS)
