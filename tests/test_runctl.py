# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from dira import config, runctl
from dira.run import Run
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

    ex = ThreadPoolExecutor(1)
    rival = []

    def tracked(cmd, *args, **kw):
        if "dira.cli" in cmd and not rival:
            # a second start between the parent's lock release and the worker's lock
            rival.append(ex.submit(_start, cfg))
            time.sleep(0.5)
        proc = real_popen(cmd, *args, **kw)
        if "dira.cli" in cmd:
            spawned.append(proc.pid)
        return proc

    monkeypatch.setattr(subprocess, "Popen", tracked)
    outcomes = [_start(cfg), rival[0].result()]
    ex.shutdown()
    started = next(o for o in outcomes if isinstance(o, dict))
    refused = next(o for o in outcomes if isinstance(o, RuntimeError))
    # one worker; on Windows a venv python.exe is a launcher, so its pid is not the worker's
    assert "already running" in str(refused) and len(spawned) == 1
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
    assert out["state"] == "stopped" and out["next"] == "run() to resume"
    assert Run(cfg.run_root).read_progress()["stopped"] is True
    (cfg.run_root / runctl.PID).write_text("999999")
    assert runctl.status(cfg)["state"] == "stopped"
    assert not runctl.stop(cfg)["stopped"]
    proc = real_popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (cfg.run_root / runctl.PID).write_text(str(proc.pid))
        assert runctl.status(cfg)["state"] == "stopped"
        out = runctl.stop(cfg)
        assert not out["stopped"] and out["note"] == "no live run" and out["state"] == "stopped"
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()


def test_a_run_without_an_end_mark_crashed_and_status_follows_the_last_start(
    synthetic_run, project_dir
):
    p = synthetic_run
    p.progress(stage="train", started=time.time())
    st = runctl.status(project_dir)
    assert st["state"] == "crashed" and st["stage"] == "train" and "log" in st
    assert st["next"] == "run() to resume"
    p.progress(error="boom")
    assert runctl.status(project_dir)["state"] == "failed"
    trial = config.trial(project_dir)
    (project_dir.project_dir / "runs" / runctl.LAST).write_text(trial.name)
    assert runctl.status(project_dir) == {
        "run": "demo-trial",
        "state": "not_started",
        "next": "run(trial=true)",
    }


def test_a_start_waits_for_the_live_run_and_a_trial_keeps_its_last_run_on_a_bad_pipeline(
    synthetic_run, project_dir
):
    trial = config.trial(project_dir)
    (project_dir.project_dir / "runs" / runctl.LAST).write_text(project_dir.name)
    held = runctl.lock(synthetic_run.root)
    try:
        with pytest.raises(RuntimeError, match=f"run '{project_dir.name}' is live"):
            runctl.start(trial, fresh=True)
    finally:
        held.close()
    old = trial.run_root / "run.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    project_dir.pipeline_path.write_text("raise RuntimeError('broken')\n")
    with pytest.raises(RuntimeError, match="broken"):
        runctl.start(trial, fresh=True)
    assert old.exists()
