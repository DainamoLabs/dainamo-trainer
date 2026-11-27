"""The computer's own file dialog, opened by the server for a browser on the same machine.

A web page can't learn where a file it's given is (the browser's upload dialog hands over the contents only), but a
profile needs the file's path, so Browse opens the system's dialog from here and returns the path chosen. Only for a
request from this machine, with a desktop to show it on: zenity or kdialog on Linux, AppleScript on macOS,
Windows Forms through PowerShell on Windows. Otherwise (another device, a reverse proxy, SSH, no display, no dialog
program) it's unavailable and the page uses its own file browser.

Nothing from the request reaches a shell: each program gets its arguments as a list, and the PowerShell script and
AppleScript take theirs from the environment and argv. One dialog is open at a time.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import subprocess
import sys
import threading

TIMEOUT = 30 * 60  # a dialog left open this long is closed
_open = threading.Lock()
_EXT = re.compile(r"^\.[A-Za-z0-9_]{1,16}$")


class Busy(Exception):
    """A dialog is already open."""


class Failed(Exception):
    """The dialog program couldn't run, or ended with an error."""


def is_local(client_host: str | None, headers) -> bool:
    """A request from this machine itself, not passed on by a proxy (whose own address is local)."""
    if any(h in headers for h in ("x-forwarded-for", "forwarded", "x-real-ip")):
        return False
    try:
        return ipaddress.ip_address(client_host or "").is_loopback
    except ValueError:
        return False


def tool() -> str | None:
    """The dialog program this machine can show a dialog with, or None."""
    if sys.platform == "win32":
        return None if os.environ.get("SSH_CONNECTION") else shutil.which("powershell") and "powershell"
    if sys.platform == "darwin":
        return None if os.environ.get("SSH_CONNECTION") else shutil.which("osascript") and "osascript"
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None
    for name in ("zenity", "kdialog"):
        if shutil.which(name):
            return name
    return None


def _start(start: str, mode: str) -> tuple[str, str]:
    """The folder to open in, and the file to have selected ("" for none)."""
    p = os.path.abspath(os.path.expanduser(start or "~"))
    if mode == "file" and os.path.isfile(p):
        return os.path.dirname(p), p
    while p and not os.path.isdir(p):  # a typed path that isn't there yet: its nearest folder that is
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return (p if os.path.isdir(p) else os.path.expanduser("~")), ""


def _exts(exts: str) -> list[str]:
    return [e.lower() for e in (x.strip() for x in exts.split(",")) if _EXT.match(e)]


def command(name: str, mode: str, start: str, exts: str, title: str) -> tuple[list[str], dict[str, str]]:
    """The dialog program's command line, and the environment it adds."""
    folder, file = _start(start, mode)
    patterns = [f"*{e}" for e in _exts(exts)]
    if name == "zenity":
        cmd = ["zenity", "--file-selection", f"--title={title}", f"--filename={file or folder + os.sep}"]
        if mode == "dir":
            cmd.append("--directory")
        elif patterns:
            cmd += [f"--file-filter={', '.join(patterns)} | {' '.join(patterns)}", "--file-filter=All files | *"]
        return cmd, {}
    if name == "kdialog":
        if mode == "dir":
            return ["kdialog", "--title", title, "--getexistingdirectory", folder], {}
        filt = f"{' '.join(patterns)}|{', '.join(patterns)}" if patterns else ""
        return ["kdialog", "--title", title, "--getopenfilename", file or folder, *([filt] if filt else [])], {}
    if name == "osascript":
        what = "choose folder" if mode == "dir" else "choose file"
        script = [
            "on run argv",
            f"POSIX path of ({what} with prompt (item 1 of argv) default location (POSIX file (item 2 of argv)))",
            "end run",
        ]
        return ["osascript", *(a for line in script for a in ("-e", line)), title, folder], {}
    if name == "powershell":
        if mode == "dir":
            body = ("$d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = $env:DAINAMO_DIALOG_TITLE; "
                    "$d.SelectedPath = $env:DAINAMO_DIALOG_START; $ok = $d.ShowDialog($owner); $p = $d.SelectedPath")
        else:
            body = ("$d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = $env:DAINAMO_DIALOG_TITLE; "
                    "$d.InitialDirectory = $env:DAINAMO_DIALOG_START; $d.FileName = $env:DAINAMO_DIALOG_FILE; "
                    "$d.Filter = $env:DAINAMO_DIALOG_FILTER; $ok = $d.ShowDialog($owner); $p = $d.FileName")
        script = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
                  "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true; ShowInTaskbar = $false}; "
                  f"{body}; if ($ok -eq 'OK') {{ [Console]::Out.Write($p) }}")
        filt = f"{', '.join(patterns)}|{';'.join(patterns)}|All files|*.*" if patterns else "All files|*.*"
        env = {"DAINAMO_DIALOG_TITLE": title, "DAINAMO_DIALOG_START": folder,
               "DAINAMO_DIALOG_FILE": os.path.basename(file), "DAINAMO_DIALOG_FILTER": filt}
        return ["powershell", "-NoProfile", "-NonInteractive", "-STA", "-Command", script], env
    raise ValueError(name)


def pick(mode: str, start: str = "", exts: str = "", title: str = "") -> str | None:
    """Show the dialog and wait for it: the path chosen, or None if it was cancelled."""
    name = tool()
    if name is None:
        raise Failed("This machine has no file dialog to show")
    title = (title or ("Choose a folder" if mode == "dir" else "Choose a file"))[:120]
    cmd, extra = command(name, mode, start, exts, title)
    if not _open.acquire(blocking=False):
        raise Busy("A file dialog is already open")
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT, env={**os.environ, **extra},
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None
    except OSError as e:
        raise Failed(f"The file dialog couldn't open: {e}") from e
    finally:
        _open.release()
    out = r.stdout.decode("utf-8", "replace").strip()
    if r.returncode == 0 and out:
        path = out.splitlines()[0]
        return path.rstrip("/\\") if mode == "dir" and len(path) > 1 and not path.endswith(":\\") else path
    # each program's cancel: zenity and kdialog exit 1 (zenity -1 when its window is closed), AppleScript
    # reports error -128 ("User canceled"), PowerShell prints nothing
    err = r.stderr.decode("utf-8", "replace")
    if r.returncode in (0, 1, 255) and (name != "osascript" or "-128" in err):
        return None
    raise Failed(f"The file dialog ended with an error: {err.strip()[-300:] or r.returncode}")
