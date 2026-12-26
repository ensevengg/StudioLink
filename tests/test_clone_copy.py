"""Copies rebuilt by StudioLink itself clone where the filesystem can."""

import errno
import os
import sys
import types

import pytest

import studiolink.files as files_module
from studiolink.files import clone_or_copy
from studiolink.models import LinkMode
from studiolink.transactions import TRANSACTIONS

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="FICLONE is Linux")


def _source(tmp_path, data=b"GGUF" + bytes(range(256)) * 64):
    source = tmp_path / "blob"
    source.write_bytes(data)
    return source


def _fail_copyfile(*args, **kwargs):
    raise AssertionError("byte copy must not run after a clone")


@linux_only
def test_clone_success_skips_byte_copy(tmp_path, monkeypatch):
    import fcntl

    source = _source(tmp_path)
    target = tmp_path / "copy"
    calls = []

    def fake_ioctl(fd, request, arg):
        calls.append(request)
        os.write(fd, os.pread(arg, 1 << 20, 0))  # stand-in for shared extents
        return 0

    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)
    monkeypatch.setattr(files_module.shutil, "copyfile", _fail_copyfile)

    clone_or_copy(source, target)

    assert calls == [fcntl.FICLONE]
    assert target.read_bytes() == source.read_bytes()


@linux_only
@pytest.mark.parametrize("code", [errno.EXDEV, errno.EOPNOTSUPP, errno.EINVAL])
def test_refused_clone_falls_back_to_identical_copy(tmp_path, monkeypatch, code):
    import fcntl

    def refuse(fd, request, arg):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "ioctl", refuse)
    source = _source(tmp_path)
    target = tmp_path / "copy"

    clone_or_copy(source, target)

    assert target.read_bytes() == source.read_bytes()
    assert not target.is_symlink() and not target.samefile(source)


@linux_only
def test_python_without_ficlone_copies_instead(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.delattr(fcntl, "FICLONE")
    source = _source(tmp_path)
    target = tmp_path / "copy"

    clone_or_copy(source, target)

    assert target.read_bytes() == source.read_bytes()
    assert not target.is_symlink() and not target.samefile(source)


@linux_only
def test_refused_clone_and_failed_copy_leave_no_file(tmp_path, monkeypatch):
    import fcntl

    def refuse(fd, request, arg):
        raise OSError(errno.EOPNOTSUPP, "no reflinks")

    def full_disk(source, destination):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(fcntl, "ioctl", refuse)
    monkeypatch.setattr(files_module.shutil, "copyfile", full_disk)
    target = tmp_path / "copy"

    with pytest.raises(OSError) as raised:
        clone_or_copy(_source(tmp_path), target)

    assert raised.value.errno == errno.ENOSPC
    assert not target.exists()


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_other_platforms_never_touch_fcntl(tmp_path, monkeypatch, platform):
    monkeypatch.setattr(files_module, "sys", types.SimpleNamespace(platform=platform))
    monkeypatch.setitem(sys.modules, "fcntl", None)  # any import would fail
    copied = []
    real_copyfile = files_module.shutil.copyfile
    monkeypatch.setattr(
        files_module.shutil,
        "copyfile",
        lambda source, target: copied.append(source) or real_copyfile(source, target),
    )
    source = _source(tmp_path)

    clone_or_copy(source, tmp_path / "copy")

    assert copied == [source]
    assert (tmp_path / "copy").read_bytes() == source.read_bytes()


def test_symlinked_source_is_followed(tmp_path):
    source = _source(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(source)
    target = tmp_path / "copy"

    clone_or_copy(link, target)

    assert not target.is_symlink() and target.is_file()
    assert target.read_bytes() == source.read_bytes()


def test_failed_clone_and_copy_keep_old_import(library, monkeypatch):
    """Converting hard link -> copy on a full disk changes nothing."""
    config, service, _, _, blob = library
    assert service.sync(sync_all=True)[0].status == "synced"
    model = service.scan()[0]
    target = config.lmstudio_models_dir / model.user_repo / model.import_filename
    assert target.samefile(blob)

    if sys.platform == "linux":
        import fcntl

        def refuse(fd, request, arg):
            raise OSError(errno.EOPNOTSUPP, "no reflinks")

        monkeypatch.setattr(fcntl, "ioctl", refuse)

    def full_disk(source, destination):
        with open(destination, "wb") as partial:
            partial.write(b"GGUF partial")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(files_module.shutil, "copyfile", full_disk)

    result = service.sync(sync_all=True, link_mode=LinkMode.COPY)[0]

    assert result.status == "error"
    assert "No space left" in result.message
    assert target.samefile(blob)
    transactions = config.lmstudio_models_dir / TRANSACTIONS
    assert not transactions.exists() or list(transactions.iterdir()) == []


@linux_only
def test_real_clone_is_independent_of_source(tmp_path):
    import fcntl

    source = _source(tmp_path, os.urandom(1 << 20))
    probe = tmp_path / "probe"
    try:
        with source.open("rb") as src, probe.open("wb") as dst:
            fcntl.ioctl(dst.fileno(), fcntl.FICLONE, src.fileno())
    except OSError as exc:
        pytest.skip(f"no reflink support at {tmp_path}: {exc.strerror}")
    original = source.read_bytes()
    target = tmp_path / "copy"

    clone_or_copy(source, target)
    with source.open("r+b") as rewrite:
        rewrite.write(b"\0" * 4096)
    source.unlink()

    assert target.read_bytes() == original
