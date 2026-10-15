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
    assert runctl.status(cfg) == {"run": "demo", "state": "not_started", "next": "run(trial=true)"}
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
        if st.get("stage") == "label":
            break
        time.sleep(0.5)
    assert st["state"] == "running" and st["next"] == "status(wait=true)"
    assert (st["iteration"], st["of"], st["latest"]) == (0, 3, None)
    t0 = time.time()
    out = runctl.stop(cfg)
    assert out["stopped"] and time.time() - t0 < 12 and not runctl.locked(cfg.run_root)
    st = runctl.status(cfg)
    assert st["state"] == "stopped" and st["next"] == "run() to resume"
    assert Project(cfg.run_root).read_progress()["stopped"] is True
    (cfg.run_root / runctl.PID).write_text("999999")  # a stale pid is not a live run
    assert runctl.status(cfg)["state"] == "stopped"
    assert runctl.stop(cfg)["running"] is False
    proc = real_popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:  # a reused pid without the lock is never signaled
        (cfg.run_root / runctl.PID).write_text(str(proc.pid))
        assert runctl.status(cfg)["state"] == "stopped"
        assert runctl.stop(cfg) == {"stopped": False, "running": False, "note": "no live run"}
        assert proc.poll() is None
        os.kill(proc.pid, 0)
    finally:
        proc.kill()
        proc.wait()


def test_a_run_without_an_end_mark_crashed_and_status_follows_the_last_start(
    synthetic_project, project_dir
):
    from dira import config

    p = synthetic_project
    p.progress(stage="train", started=time.time())  # the worker died here: no end mark
    st = runctl.status(project_dir)
    assert st["state"] == "crashed" and st["stage"] == "train" and "log" in st
    assert st["next"] == "run() to resume"
    trial = config.trial(project_dir)
    (project_dir.project_dir / "runs" / runctl.LAST).write_text(trial.name)
    assert runctl.status(project_dir) == {
        "run": "demo-trial",
        "state": "not_started",
        "next": "run(trial=true)",
    }


def test_an_end_mark_wins_over_a_lock_still_held():
    from dira.summary import run_state

    assert run_state(True, True, {"finished": True}) == "done"  # the worker is exiting
    assert run_state(True, True, {"error": "boom"}) == "failed"
    assert run_state(True, True, {}) == "running" and run_state(True, False, {}) == "crashed"
    assert run_state(False, False, {}) == "not_started"


def test_a_start_waits_for_the_live_run_and_a_trial_keeps_its_last_run_on_a_bad_pipeline(
    synthetic_project, project_dir
):
    from dira import config

    trial = config.trial(project_dir)
    (project_dir.project_dir / "runs" / runctl.LAST).write_text(project_dir.name)
    held = runctl.lock(synthetic_project.root)  # the big run is live
    try:
        try:
            runctl.start(trial, fresh=True)
        except RuntimeError as exc:
            assert f"run '{project_dir.name}' is live" in str(exc)
        else:
            raise AssertionError("a trial started beside a live run")
    finally:
        held.close()
    old = trial.run_root / "project.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    project_dir.pipeline_path.write_text("raise RuntimeError('broken')\n")
    try:
        runctl.start(trial, fresh=True)
    except RuntimeError as exc:
        assert "broken" in str(exc)
    assert old.exists()  # the last trial stays until a new one can start
