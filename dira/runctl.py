# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The detached run: `start` spawns `dira run` in its own session, `status` reads progress.json
(long-polling until the next iteration lands), `stop` kills the process group.

A worker holds an exclusive `flock` on run.lock for its whole life. `start` takes the lock
before it checks or spawns anything and hands the open descriptor to the child, so two starts
cannot both spawn; "running" means the lock is held, not that a number in run.pid is alive."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from dira import config, export
from dira.config import Config
from dira.core import write_atomic
from dira.project import Project

PID, LOG, LOCK = "run.pid", "run.log", "run.lock"
POLL_S = 0.5


_HELD: list = []  # the lock a foreground worker keeps open for the rest of its life


def lock(root: Path):
    """The run's exclusive lock as an open file, or None when another process holds it. The
    lock lasts as long as the file stays open, in this process or a child that inherits it."""
    f = (root / LOCK).open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def locked(root: Path) -> bool:
    """Whether a worker holds this run's lock."""
    if not (root / LOCK).exists():
        return False
    f = lock(root)
    if f is None:
        return True
    f.close()
    return False


def hold(root: Path) -> bool:
    """Take the run's lock for the rest of this process and record its pid; False when held."""
    f = lock(root)
    if f is None:
        return False
    _HELD.append(f)
    write_atomic(root / PID, str(os.getpid()))
    return True


def _wait(root: Path, seconds: float) -> bool:
    end = time.time() + seconds
    while locked(root) and time.time() < end:
        time.sleep(0.1)
    return not locked(root)


def _signal(pid: int, sig: int) -> None:
    """Signal the worker; its whole group only when it leads one (a detached start), so a
    foreground worker's shell is never signaled."""
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def read_pid(root: Path) -> int | None:
    path = root / PID
    try:
        return int(path.read_text().strip()) if path.exists() else None
    except ValueError:
        return None


def start(cfg: Config, iters: int | None = None, env: dict[str, str] | None = None) -> dict:
    root = cfg.run_root
    root.mkdir(parents=True, exist_ok=True)
    held = lock(root)
    if held is None:
        raise RuntimeError(f"already running (pid {read_pid(root)}); call status or stop")
    with held:  # the child inherits the locked descriptor; closing ours leaves it held
        if config.brief_pending(cfg):
            raise RuntimeError(
                "brief=research but dira/BRIEF.md is missing: write it, or setup(brief='infer')"
            )
        resumed = (root / "project.json").exists()
        if not resumed:
            from dira import loop  # the loop's imports (sklearn, pandas) stay off the status path

            loop.create(root, cfg)
        project = Project(root)
        if drift := project.drift(cfg):
            raise RuntimeError(
                f"run '{cfg.name}' was set up with different {', '.join(drift)}: it keeps its "
                "own settings. Restore them, or setup(name=...) to start a new run"
            )
        n = int(iters or project.k["max_iters"])
        cmd = [sys.executable, "-P", "-m", "dira.cli", "run", "--project", str(root)]
        cmd += ["--iters", str(n), "--holds-lock"]
        with (root / LOG).open("ab") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(held.fileno(),),
                env=env,  # None: this process's own
            )
        write_atomic(root / PID, str(proc.pid))
        project.progress(
            finished=False, stopped=False, error=None, stage="starting", started=time.time()
        )
    return {
        "pid": proc.pid,
        "log": str(root / LOG),
        "run_root": str(root),
        "out_dir": str(cfg.out_dir),
        "iters": n,
        "resumed": resumed,
    }


def tail(path: Path, n: int = 10) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(errors="replace").splitlines()[-n:]


def status(cfg: Config, wait: bool = False, timeout_s: float = 110.0) -> dict:
    root = cfg.run_root
    if not (root / "project.json").exists():
        return {"exists": False, "running": False, "next": "run"}
    project = Project(root)
    before = project.read_progress().get("iterations_done", 0)
    t0 = time.time()
    while True:
        prog = project.read_progress()
        pid = read_pid(root)
        running = locked(root)
        done = prog.get("finished") or prog.get("stopped") or prog.get("error")
        moved = prog.get("iterations_done", 0) > before
        if not wait or moved or done or not running or time.time() - t0 >= timeout_s:
            break
        time.sleep(POLL_S)
    project = Project(root)  # re-read after the wait
    out_dir = Path(project.meta["out_dir"])
    outs = [str(p) for p in (out_dir / f for f in export.FILES.values()) if p.exists()]
    st = project.status() | {
        "exists": True,
        "running": running,
        "pid": pid if running else None,
        "progress": prog,
        "finished": bool(prog.get("finished")),
        "stopped": bool(prog.get("stopped")),
        "error": prog.get("error"),
        "last_log": tail(root / LOG),
        "out": outs,
    }
    if running:
        st["next"] = "status(wait=true)"
    elif st["finished"] or st["stopped"] or st["error"]:
        st["next"] = "read the report" if outs else "run() to resume"
    else:
        st["next"] = "run() to resume"
    return st


def stop(cfg: Config, grace_s: float = 10.0) -> dict:
    root = cfg.run_root
    pid = read_pid(root)
    if pid is None or not locked(root):  # a pid without the lock is never signaled
        return {"stopped": False, "running": False, "note": "no live run"}
    _signal(pid, signal.SIGTERM)
    if not _wait(root, grace_s):
        _signal(pid, signal.SIGKILL)
        _wait(root, 2)
    (root / PID).unlink(missing_ok=True)
    if (root / "project.json").exists():
        Project(root).progress(stopped=True, stage="stopped")
    return {"stopped": True, "running": False, "pid": pid}
