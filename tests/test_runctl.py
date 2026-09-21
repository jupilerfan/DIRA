# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""start, status and stop of the detached run: one worker at a time, and only a worker that
holds the run's lock is ever signaled."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from dira import runctl
from dira.project import Project
from tests.fixtures.fake_cli import install


def _start(cfg):
    try:
        return runctl.start(cfg, iters=1)
    except RuntimeError as exc:
        return exc


def test_start_status_stop(project_dir, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="sleep", FAKE_SLEEP="30")
    cfg = project_dir
    assert runctl.status(cfg) == {"exists": False, "running": False, "next": "run"}
    spawned = []
    real_popen = subprocess.Popen

    def tracked(cmd, *args, **kw):
        proc = real_popen(cmd, *args, **kw)
        if "dira.cli" in cmd:
            spawned.append(proc.pid)
        return proc

    monkeypatch.setattr(subprocess, "Popen", tracked)
    with ThreadPoolExecutor(2) as ex:  # simultaneous starts: one worker, one refusal
        outcomes = [f.result() for f in [ex.submit(_start, cfg) for _ in range(2)]]
    started = next(o for o in outcomes if isinstance(o, dict))
    refused = next(o for o in outcomes if isinstance(o, RuntimeError))
    assert "already running" in str(refused) and spawned == [started["pid"]]
    assert not started["resumed"]
    deadline = time.time() + 20
    while time.time() < deadline:
        st = runctl.status(cfg)
        if st["progress"].get("stage") == "label":
            break
        time.sleep(0.5)
    assert st["running"] and st["pid"] == started["pid"] and st["next"] == "status(wait=true)"
    t0 = time.time()
    out = runctl.stop(cfg)
    assert out["stopped"] and time.time() - t0 < 12 and not runctl.locked(cfg.run_root)
    st = runctl.status(cfg)
    assert not st["running"] and st["stopped"] and st["next"] == "run() to resume"
    assert Project(cfg.run_root).read_progress()["stopped"] is True
    (cfg.run_root / runctl.PID).write_text("999999")  # a stale pid is not a live run
    assert runctl.status(cfg)["running"] is False
    assert runctl.stop(cfg)["running"] is False
    proc = real_popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:  # a reused pid without the lock is never signaled
        (cfg.run_root / runctl.PID).write_text(str(proc.pid))
        assert runctl.status(cfg)["running"] is False
        assert runctl.stop(cfg) == {"stopped": False, "running": False, "note": "no live run"}
        assert proc.poll() is None
        os.kill(proc.pid, 0)
    finally:
        proc.kill()
        proc.wait()
