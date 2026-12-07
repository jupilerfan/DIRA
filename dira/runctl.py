# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dira import proc
from dira.agents import runners
from dira.config import Config, settings_for
from dira.core import _settled, write_atomic
from dira.run import Run, is_run, load_pipeline

PID, LOG, LOCK = "run.pid", "run.log", "run.lock"
LAST = "LAST"
POLL_S = 0.5


_HELD: list = []


def lock(root: Path):
    return proc.lock(root / LOCK)


def locked(root: Path) -> bool:
    if not (root / LOCK).exists():
        return False
    f = lock(root)
    if f is None:
        return True
    f.close()
    return False


def hold(root: Path, wait_s: float = 5.0) -> bool:
    end = time.time() + wait_s
    while (f := lock(root)) is None:
        if time.time() > end:
            return False
        time.sleep(0.05)
    _HELD.append(f)
    write_atomic(root / PID, str(os.getpid()))
    return True


def _wait(root: Path, seconds: float) -> bool:
    end = time.time() + seconds
    while locked(root) and time.time() < end:
        time.sleep(0.1)
    return not locked(root)


def read_pid(root: Path) -> int | None:
    path = root / PID
    try:
        return int(_settled(path.read_text, "utf-8").strip()) if path.exists() else None
    except ValueError:
        return None


def live(root: Path) -> bool:
    if not locked(root):
        return False
    if not is_run(root):
        return True
    prog = Run(root).read_progress()
    return not (prog.get("finished") or prog.get("stopped") or prog.get("error"))


def current(cfg: Config) -> tuple[str, Path]:
    runs = cfg.run_root.parent
    name = (
        _settled((runs / LAST).read_text, "utf-8").strip() if (runs / LAST).exists() else ""
    ) or cfg.name
    return name, runs / name


def _wait_for_worker(
    root: Path, worker: subprocess.Popen | proc.Process, timeout_s: float = 120
) -> int:
    end = time.time() + timeout_s
    while time.time() < end:
        if (pid := read_pid(root)) is not None:
            return pid
        if worker.poll() is not None:
            break
        time.sleep(0.05)
    proc.kill_tree(worker.pid)
    raise RuntimeError("the run did not start: " + " ".join(tail(root / LOG)))


def gate(root: Path):
    root.parent.mkdir(parents=True, exist_ok=True)
    return proc.wait_lock(root.parent / "start.lock")


def start(cfg: Config, iters: int | None = None, fresh: bool = False) -> dict:
    # held until the worker owns the run, so a second start or a stop waits for it
    with gate(cfg.run_root):
        return _start(cfg, iters, fresh)


def _start(cfg: Config, iters: int | None, fresh: bool) -> dict:
    root = cfg.run_root
    other, other_root = current(cfg)
    if other_root != root and live(other_root):
        raise RuntimeError(f"run '{other}' is live: stop() it first")
    resume = is_run(root) and not fresh
    name = Run(root).settings["runner"] if resume else settings_for(cfg)["runner"]
    if runners.find(name) is None:
        exe = name + (".exe" if os.name == "nt" else "")
        fix = "set [runner] name in dira/config.toml"
        if resume:
            fix = "start a new run with setup(name=...)"
        raise RuntimeError(f"the {exe} CLI is not on PATH: install it, or {fix}")
    if fresh and is_run(root):
        load_pipeline(cfg)
        held = lock(root)
        if held is None:
            raise RuntimeError(f"run '{cfg.name}' is running; call status or stop")
        with held:
            for p in root.iterdir():  # not the lock we hold: Windows cannot delete an open file
                if p.name != LOCK:
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
            shutil.rmtree(cfg.out_dir, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    held = lock(root)
    if held is None:
        raise RuntimeError(f"already running (pid {read_pid(root)}); call status or stop")
    with held:
        resumed = is_run(root)
        if not resumed:
            from dira import loop

            loop.create(root, cfg)
        run = Run(root)
        if drift := run.drift(cfg):
            raise RuntimeError(
                f"run '{cfg.name}' was set up with different {', '.join(drift)}: it keeps its "
                "own config. Restore it, or setup(name=...) to start a new run"
            )
        n = int(iters or run.settings["max_iters"])
        cmd = [sys.executable, "-P", "-m", "dira.cli", "run", "--project", str(root)]
        cmd += ["--iters", str(n)]
        (root / PID).unlink(missing_ok=True)
        write_atomic(root.parent / LAST, cfg.name)
        run.progress(
            finished=False, stopped=False, error=None, stage="starting", started=time.time()
        )
    # the worker takes the lock itself: Windows cannot hand a lock to a child process
    worker = proc.detach(cmd, root, root / LOG)
    pid = _wait_for_worker(root, worker)
    return {
        "pid": pid,
        "log": str(root / LOG),
        "run_root": str(root),
        "out_dir": str(cfg.out_dir),
        "iters": n,
        "resumed": resumed,
    }


def run_state(exists: bool, running: bool, prog: dict) -> str:
    if not exists:
        return "not_started"
    for key, state in (("finished", "done"), ("stopped", "stopped"), ("error", "failed")):
        if prog.get(key):
            return state
    return "running" if running else "crashed"


def latest(run) -> dict | None:
    done = run.finished()
    rows = [r for r in run.history() if r["iteration"] in done]
    if not rows:
        return None
    summary = rows[-1]
    t = summary["iteration"]
    before = rows[-2]["n_labels"] if len(rows) > 1 else 0
    return {
        "iteration": t,
        "labels_added": int(summary.get("n_labels") or 0) - int(before or 0),
        "n_labels": summary.get("n_labels"),
        "changed": summary.get("changed"),
        "mean_uncertainty": summary.get("mean_uncertainty"),
        "tokens": run.tokens(t),
        "usd": round(run.spent_usd(t), 2),
    }


def next_step(state: str, trial: bool, outputs: list[str]) -> str:
    if state == "not_started":
        return "run(trial=true)"
    if state == "running":
        return "status(wait=true)"
    if state == "done":
        shown = "labels and map" if any(o.endswith("map.tif") for o in outputs) else "labels"
        return (
            f"show the trial's {shown}, and on a yes call run()"
            if trial
            else ("summarize report.md" if outputs else "run() to resume")
        )
    if state == "failed":
        return "fix pipeline.py, then run(trial=true)" if trial else "run() to resume"
    return "run(trial=true)" if trial else "run() to resume"


def status_reply(name: str, root: Path, prog: dict, running: bool, log: list[str]) -> dict:
    from dira import export

    exists = is_run(root)
    state = run_state(exists, running, prog)
    out: dict = {"run": name, "state": state}
    if not exists:
        return out | {"next": next_step(state, False, [])}
    run = Run(root)
    out_dir = Path(run.meta["out_dir"])
    outputs = [str(p) for p in (out_dir / f for f in export.FILES.values()) if p.exists()]
    out |= {
        "iteration": int(prog.get("iterations_done", 0)),
        "of": int(run.settings["max_iters"]),
        "latest": latest(run),
        "tokens": run.tokens(),
        "usd": round(run.spent_usd(), 2),
    }
    if state in ("running", "crashed"):
        out["stage"] = prog.get("stage")
    if state in ("done", "stopped"):
        out["reason"] = prog.get("reason") or state
    if state == "failed":
        out["error"] = prog.get("error")
    if state in ("failed", "crashed"):
        out["log"] = log
    if outputs:
        out["outputs"] = outputs
    out["next"] = next_step(state, bool(run.snapshot.project.get("trial")), outputs)
    return out


def tail(path: Path, n: int = 10) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(errors="replace", encoding="utf-8").splitlines()[-n:]


def status(cfg: Config, wait: bool = False, timeout_s: float = 110.0) -> dict:
    name, root = current(cfg)
    if not is_run(root):
        return status_reply(name, root, {}, False, [])
    run = Run(root)
    before = run.read_progress().get("iterations_done", 0)
    t0 = time.time()
    while True:
        prog = run.read_progress()
        running = locked(root)
        done = prog.get("finished") or prog.get("stopped") or prog.get("error")
        moved = prog.get("iterations_done", 0) > before
        if not wait or moved or done or not running or time.time() - t0 >= timeout_s:
            break
        time.sleep(POLL_S)
    return status_reply(name, root, prog, running, tail(root / LOG))


def stop(cfg: Config, grace_s: float = 10.0) -> dict:
    root = current(cfg)[1]
    with gate(root):
        pid = read_pid(root)
        if pid is None or not locked(root):
            return {"stopped": False, "note": "no live run"} | status(cfg)
        proc.kill_tree(pid, force=False)
        if not _wait(root, grace_s):
            proc.kill_tree(pid)
            _wait(root, 2)
        (root / PID).unlink(missing_ok=True)
        if is_run(root):
            Run(root).progress(stopped=True, stage="stopped")
    return {"stopped": True, "pid": pid} | status(cfg)
