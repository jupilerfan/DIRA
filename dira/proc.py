# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any

WINDOWS = os.name == "nt"


def _take(f: IO) -> bool:
    try:
        if WINDOWS:
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def lock(path: Path) -> IO | None:
    f = path.open("a", encoding="utf-8")
    if _take(f):
        return f
    f.close()
    return None


def wait_lock(path: Path) -> IO:
    f = path.open("a", encoding="utf-8")
    while not _take(f):
        time.sleep(0.05)
    return f


def spawn(cmd: list[str], **kw: Any) -> subprocess.Popen:
    if not WINDOWS:
        return subprocess.Popen(cmd, start_new_session=True, **kw)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    try:
        # leave the caller's job object, which may close with the caller (an MCP client, a CI step)
        return subprocess.Popen(
            cmd, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw
        )
    except PermissionError:
        return subprocess.Popen(cmd, creationflags=flags, **kw)


def detach(cmd: list[str], cwd: Path, log: Path) -> subprocess.Popen | Process:
    if WINDOWS:
        # a caller's job object, such as Copilot CLI's, kills the worker when it closes, and
        # breakaway can fail without an error: WMI starts the worker outside every job
        with contextlib.suppress(RuntimeError, OSError):
            return _wmi(cmd, cwd, log)
    with log.open("ab") as f:
        return spawn(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)


def _wmi(cmd: list[str], cwd: Path, log: Path) -> Process:
    quoted = " ".join(f'"{part}"' for part in cmd)
    line = f'cmd /d /c "{quoted} >> "{log}" 2>&1"'
    root = os.environ.get("SystemRoot", r"C:\Windows")
    powershell = Path(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    out = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", WMI_CREATE],
        env=os.environ | {"DIRA_WMI_LINE": line, "DIRA_WMI_CWD": str(cwd)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    if out.returncode != 0 or not out.stdout.strip().isdigit():
        raise RuntimeError(f"could not start the worker through WMI: {out.stderr.strip()[-300:]}")
    return Process(int(out.stdout.strip()))


WMI_CREATE = """
$vars = Get-ChildItem env: | Where-Object Name -notlike 'DIRA_WMI_*' |
  ForEach-Object { "$($_.Name)=$($_.Value)" }
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
  EnvironmentVariables = [string[]]$vars; ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = $env:DIRA_WMI_LINE; CurrentDirectory = $env:DIRA_WMI_CWD
  ProcessStartupInformation = $startup }
if ($r.ReturnValue -ne 0) {
  [Console]::Error.WriteLine("Win32_Process.Create returned $($r.ReturnValue)"); exit 1 }
$r.ProcessId
"""


class Process:
    def __init__(self, pid: int):
        self.pid = pid

    def poll(self) -> int | None:
        if sys.platform != "win32":
            raise NotImplementedError("Process.poll is Windows only")
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, self.pid)
        if not h:
            return 0
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return None if code.value == 259 else code.value


def kill_tree(pid: int, force: bool = True) -> None:
    if WINDOWS:  # no SIGTERM to deliver: end the process and its descendants
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        subprocess.run([taskkill, "/T", "/F", "/PID", str(pid)], capture_output=True)
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass
