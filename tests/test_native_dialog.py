"""The computer's own file dialog (``server.native_dialog``): only for a browser on this machine, never through a
shell, each program's command line, a stand-in zenity's choice, cancel and error, one dialog at a time, and the routes.

    .venv/bin/python -m pytest tests/test_native_dialog.py -v
"""

import os
import stat
import sys
import tempfile

os.environ.setdefault("DAINAMO_DATA", tempfile.mkdtemp(prefix="dainamo-test-"))
os.environ.setdefault("DAINAMO_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from dainamo.server import native_dialog as nd  # noqa: E402
from dainamo.server.app import app  # noqa: E402


def test_only_a_request_from_this_machine_not_through_a_proxy():
    assert nd.is_local("127.0.0.1", {}) and nd.is_local("::1", {}) and nd.is_local("127.0.0.5", {})
    assert not nd.is_local("192.168.1.20", {}) and not nd.is_local("testclient", {}) and not nd.is_local(None, {})
    assert not nd.is_local("127.0.0.1", {"x-forwarded-for": "203.0.113.9"})  # a reverse proxy on this machine
    assert not nd.is_local("127.0.0.1", {"forwarded": "for=203.0.113.9"})


def test_no_desktop_no_dialog(monkeypatch):
    if sys.platform in ("win32", "darwin"):
        monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 5 6.7.8.9 22")
    else:
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert nd.tool() is None


def test_command_lines_take_the_request_as_arguments_only(tmp_path):
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"x")
    title = 'Choose "it"; rm -rf ~ $(x)'
    exts = ".safetensors,.gguf,.x;rm,../y"  # only real extensions get through

    cmd, env = nd.command("zenity", "file", str(model), exts, title)
    assert cmd[:2] == ["zenity", "--file-selection"] and f"--title={title}" in cmd
    assert f"--filename={model}" in cmd  # a file that's there is selected
    assert "--file-filter=*.safetensors, *.gguf | *.safetensors *.gguf" in cmd and env == {}
    cmd, _ = nd.command("zenity", "dir", str(tmp_path / "not" / "there"), "", title)
    assert f"--filename={tmp_path}{os.sep}" in cmd and "--directory" in cmd  # its nearest folder that is

    cmd, _ = nd.command("kdialog", "file", "", ".safetensors", title)
    assert cmd == ["kdialog", "--title", title, "--getopenfilename", os.path.expanduser("~"),
                   "*.safetensors|*.safetensors"]

    cmd, _ = nd.command("osascript", "dir", str(tmp_path), "", title)
    assert cmd[-2:] == [title, str(tmp_path)] and title not in " ".join(cmd[:-2])  # argv, not the script

    cmd, env = nd.command("powershell", "file", str(model), exts, title)
    assert title not in cmd[-1] and str(tmp_path) not in cmd[-1]  # the environment, not the script
    assert env == {"DAINAMO_DIALOG_TITLE": title, "DAINAMO_DIALOG_START": str(tmp_path),
                   "DAINAMO_DIALOG_FILE": "model.safetensors",
                   "DAINAMO_DIALOG_FILTER": "*.safetensors, *.gguf|*.safetensors;*.gguf|All files|*.*"}


@pytest.fixture
def fake_zenity(tmp_path, monkeypatch):
    """A stand-in zenity on PATH that answers with $FAKE_OUT and exits with $FAKE_CODE, and records its arguments."""
    if sys.platform == "win32":
        pytest.skip("a shell-script stand-in")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    z = bin_dir / "zenity"
    z.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$FAKE_ARGS"\nprintf "%s" "$FAKE_OUT"\nexit "$FAKE_CODE"\n')
    z.chmod(z.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args"))
    monkeypatch.setattr(nd, "tool", lambda: "zenity")

    def answer(out: str, code: int = 0):
        monkeypatch.setenv("FAKE_OUT", out)
        monkeypatch.setenv("FAKE_CODE", str(code))
    return answer


def test_the_choice_cancel_and_an_error(fake_zenity, tmp_path):
    fake_zenity("/models/moss base.safetensors\n")
    assert nd.pick("file", "", ".safetensors", "Choose the diffusion model") == "/models/moss base.safetensors"
    assert "--title=Choose the diffusion model" in (tmp_path / "args").read_text().splitlines()
    fake_zenity("/models/loras/\n")
    assert nd.pick("dir") == "/models/loras"
    fake_zenity("", 1)
    assert nd.pick("file") is None  # cancelled
    fake_zenity("", 5)
    with pytest.raises(nd.Failed):
        nd.pick("file")


def test_one_dialog_at_a_time(fake_zenity):
    fake_zenity("/a.safetensors")
    assert nd._open.acquire(blocking=False)  # one's open
    try:
        with pytest.raises(nd.Busy):
            nd.pick("file")
    finally:
        nd._open.release()
    assert nd.pick("file") == "/a.safetensors"


def test_the_routes_answer_only_a_browser_on_this_machine(fake_zenity):
    fake_zenity("/models/vae.safetensors")
    with TestClient(app, client=("192.168.1.20", 50000)) as remote:
        assert remote.get("/api/fs/native").json() == {"available": False}
        assert remote.post("/api/fs/pick", json={"mode": "file"}).status_code == 403
    with TestClient(app, client=("127.0.0.1", 50000)) as local:
        assert local.get("/api/fs/native").json() == {"available": True}
        assert local.post("/api/fs/pick", json={"mode": "file"}).json() == {"path": "/models/vae.safetensors"}
        assert local.post("/api/fs/pick", json={"mode": "x"}).status_code == 422
        # another website can't open it (the cross-site guard), nor a request passed on by a proxy
        assert local.post("/api/fs/pick", json={"mode": "file"}, headers={"sec-fetch-site": "cross-site"}).status_code == 403
        assert local.post("/api/fs/pick", json={"mode": "file"}, headers={"x-forwarded-for": "1.2.3.4"}).status_code == 403
        fake_zenity("", 5)
        assert local.post("/api/fs/pick", json={"mode": "file"}).status_code == 503  # the page uses its own then
        nd._open.acquire()
        try:
            assert local.post("/api/fs/pick", json={"mode": "file"}).status_code == 409
        finally:
            nd._open.release()


def test_a_dialog_left_open_is_closed(fake_zenity, monkeypatch):
    fake_zenity("")
    monkeypatch.setattr(nd, "TIMEOUT", 0.01)
    monkeypatch.setattr(nd.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(nd.subprocess.TimeoutExpired("z", 0)))
    assert nd.pick("file") is None
    assert nd._open.acquire(blocking=False)  # and the next one can open
    nd._open.release()
