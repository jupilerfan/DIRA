# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from dira import config, loop, proc, runctl
from dira.agents import runner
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
    real_detach = proc.detach

    ex = ThreadPoolExecutor(1)
    rival = []

    def tracked(cmd, *args):
        if not rival:
            # a second start between the parent's lock release and the worker's lock
            rival.append(ex.submit(_start, cfg))
            time.sleep(0.5)
        spawned.append(cmd)
        return real_detach(cmd, *args)

    monkeypatch.setattr(proc, "detach", tracked)
    outcomes = [_start(cfg), rival[0].result()]
    ex.shutdown()
    started = next(o for o in outcomes if isinstance(o, dict))
    refused = next(o for o in outcomes if isinstance(o, RuntimeError))
    # one worker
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
    sleeper = real_popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (cfg.run_root / runctl.PID).write_text(str(sleeper.pid))
        assert runctl.status(cfg)["state"] == "stopped"
        out = runctl.stop(cfg)
        assert not out["stopped"] and out["note"] == "no live run" and out["state"] == "stopped"
        assert sleeper.poll() is None
    finally:
        sleeper.kill()
        sleeper.wait()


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


def test_a_start_waits_for_the_live_run_and_a_trial_keeps_its_last_run_on_a_bad_setup(
    synthetic_run, project_dir, tmp_path, monkeypatch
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
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError, match="CLI is not on PATH"):
        runctl.start(trial, fresh=True)
    assert old.exists()
    install(tmp_path, monkeypatch.setenv, "claude")
    config.save(project_dir.project_dir, runner={"name": "claude"})
    with pytest.raises(RuntimeError, match="copilot(.exe)? CLI is not on PATH"):
        runctl.start(config.load(project_dir.project_dir))
    monkeypatch.setenv("PATH", path)
    project_dir.pipeline_path.write_text("raise RuntimeError('broken')\n")
    with pytest.raises(RuntimeError, match="broken"):
        runctl.start(trial, fresh=True)
    assert old.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects")
def test_a_run_outlives_a_caller_whose_job_kills_its_processes(project_dir, tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes

    assert sys.platform == "win32"

    class Limits(ctypes.Structure):
        _fields_ = [
            ("times", ctypes.c_int64 * 2),
            ("flags", wintypes.DWORD),
            ("sizes", ctypes.c_size_t * 2),
            ("active", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("classes", wintypes.DWORD * 2),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", Limits), ("io", ctypes.c_uint64 * 6), ("mem", ctypes.c_size_t * 4)]

    install(tmp_path, monkeypatch.setenv, FAKE_MODE="sleep", FAKE_SLEEP="30")
    k32 = ctypes.WinDLL("kernel32")
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # kill on close, and no breakaway: Copilot CLI's job
    assert k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    code = "import sys; from dira import config, runctl; runctl.start(config.load(sys.argv[1]), 1)"
    caller = subprocess.Popen(
        [sys.executable, "-c", code, str(project_dir.project_dir)], creationflags=0x4
    )
    k32.OpenProcess.restype = wintypes.HANDLE
    handle = k32.OpenProcess(0x1F0FFF, False, caller.pid)
    assert k32.AssignProcessToJobObject(job, handle)
    ctypes.WinDLL("ntdll").NtResumeProcess(wintypes.HANDLE(handle))
    assert caller.wait(60) == 0
    k32.CloseHandle(handle)
    k32.CloseHandle(job)
    time.sleep(1)
    assert runctl.status(project_dir)["state"] == "running"
    assert runctl.stop(project_dir)["state"] == "stopped"


@pytest.mark.skipif(os.name == "nt", reason="a test cannot send Ctrl+C to one Windows process")
def test_ctrl_c_stops_a_foreground_run_and_its_labelers(project_dir, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="sleep", FAKE_SLEEP="60", FAKE_IGNORE_TERM="1")
    root = project_dir.run_root
    loop.create(root, project_dir)
    cmd = [sys.executable, "-m", "dira.cli", "run", "--project", str(root), "--iters", "1"]
    worker = subprocess.Popen(cmd, cwd=root)
    calls = tmp_path / "calls.txt"
    try:
        deadline = time.time() + 20
        while (
            time.time() < deadline and len(calls.read_text().split() if calls.exists() else []) < 2
        ):
            time.sleep(0.1)
        worker.send_signal(signal.SIGINT)
        assert worker.wait(timeout=10) == 130
    finally:
        if worker.poll() is None:
            proc.kill_tree(worker.pid)
    assert Run(root).read_progress()["stopped"] is True
    assert runctl.status(project_dir)["state"] == "stopped"
    pids = calls.read_text().split()
    jobs = [p.parent for p in root.glob("iterations/*/runs/*/*/argv.json")]
    assert len(pids) >= 2 and jobs
    for pid in pids:
        ps = subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True)
        assert ps.stdout.strip()[:1] in ("", "Z")
    assert not any(runner.scratch_cwd(j).exists() or runner.scratch_home(j).exists() for j in jobs)
