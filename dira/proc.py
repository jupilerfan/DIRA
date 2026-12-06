# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import os
import signal
import subprocess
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
