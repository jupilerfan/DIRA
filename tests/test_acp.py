# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Copilot over ACP: one process for every job of the run, warm sessions, the stream in the
job's cc.jsonl, the same retry ladder and kill switch as a process per job, the same artifacts
as a process per job."""

import json
import threading
import time

import numpy as np
import rasterio
from PIL import Image

from dira import diagnostics, export, loop, memory
from dira.agents import acp, prompts, runner
from dira.agents.runner import read_jsonl
from dira.core import read_json
from dira.memory import Memory
from dira.project import LABELER_TOOLS, Project
from tests.conftest import LABELERS
from tests.fixtures.fake_cli import calls, install
from tests.fixtures.synthetic_project import project


def labeler_job(p: Project, name="j0_00"):
    mem = Memory(p.root)
    if not mem.tasks("open"):
        mem.add("label", "", "system", 0, unit=5)
    prompt = prompts.labeler(p.pipeline, "\n".join(memory.briefing(mem, name)))
    run_dir = p.it_dir() / "runs" / "label" / name
    return p.unit_job(prompt, run_dir, prompts.LABEL_SCHEMA, LABELER_TOOLS)


def judge_job(p: Project, tmp_path):
    png = tmp_path / "sheet.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(png)
    run_dir = p.it_dir() / "runs" / "judge"
    return p.unit_job("You judge a map of demo.", run_dir, prompts.JUDGE_SCHEMA, image=png)


def test_one_process_serves_a_whole_iteration(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = synthetic_project
    out = loop.iterate(p)
    assert out["label"]["n"] == LABELERS and out["label"]["failed"] == 0
    assert out["label"]["labeled"] + out["label"]["abstained"] == LABELERS
    assert read_json(p.it_dir(0) / "judge.json")["score"] == 5
    assert calls(tmp_path) == 1  # labelers and judge: sessions of one `copilot --acp`
    job = p.it_dir(0) / "runs" / "label" / "j0_00"
    res = json.loads((job / "result.json").read_text())
    assert res["ok"] and res["premium_requests"] == 1 and res["tokens"]["reasoning"] == 300
    assert res["tokens"]["cache_read"] == 2000 and res["tokens"]["input"] == 1000
    assert not (job / "mcp.json").exists()  # a session reads no per-job CLI config
    events = read_jsonl(job / "cc.jsonl")
    kinds = [e["params"]["update"]["sessionUpdate"] for e in events if e.get("method")]
    assert "tool_call" in kinds and "agent_message_chunk" in kinds
    assert events[-1]["type"] == "result" and events[-1]["acp"]["stopReason"] == "end_turn"
    steps = diagnostics.steps(job, read_jsonl(job / "tools.jsonl"), "copilot")
    tools = [s for s in steps if s["k"] == "tool"]
    assert tools[0]["name"] == "claim_task" and tools[0]["ok"] and tools[0]["t"] is not None
    assert steps[-1]["k"] == "answer"
    # the judge's session carried its sheet as an image block and needed no unit server
    judge = read_jsonl(p.it_dir(0) / "runs" / "judge" / "cc.jsonl")
    assert judge[-1]["acp"]["stopReason"] == "end_turn"
    assert "saw 1 panels" in json.loads((p.it_dir(0) / "judge.json").read_text())["improve"]


def test_sessions_are_warm_before_the_next_iteration(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = synthetic_project
    p.warm()
    pool = acp.pool_of(p)
    assert pool is not None
    with pool._cv:
        assert pool._cv.wait_for(lambda: len(pool._ready) >= pool.spare, timeout=30)
    assert pool.spare == p.k["workers"]
    assert p.run(labeler_job(p)).ok
    assert len(pool._ready) + pool._creating == pool.spare  # `take` tops the spares up


def test_first_job_uses_the_session_already_being_warmed(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_SESSION_DELAY="0.1")
    p = synthetic_project
    p.meta["constants"]["workers"] = 1
    p.warm()
    pool = acp.pool_of(p)
    assert pool is not None
    with pool._cv:  # the warm thread, not warm(), counts itself in
        assert pool._cv.wait_for(lambda: pool._creating or pool._ready, timeout=10)
    job = labeler_job(p)
    assert p.run(job).ok
    created = read_jsonl(pool.root / "sessions.jsonl")
    events = read_jsonl(job.run_dir / "cc.jsonl")
    used = {e["params"]["sessionId"] for e in events if e.get("method") == "session/update"}
    assert used == {created[0]["sessionId"]}


def test_rate_limited_prompt_is_retried_then_fails(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="error")
    p = synthetic_project
    t0 = time.time()
    res = p.run(judge_job(p, tmp_path))
    assert not res.ok and res.attempts == 2 and "rate limit" in res.note
    assert time.time() - t0 < 20  # a prompt-time limit is not a start-time one: no long backoff


def test_kill_live_stops_the_process_and_the_job(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="sleep", FAKE_SLEEP="30")
    p = synthetic_project
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("res", p.run(labeler_job(p))))
    t.start()
    deadline = time.time() + 20
    while time.time() < deadline:  # until the prompt is in flight: its sink is registered
        pool = acp.pool_of(p)
        if pool is not None and pool._proc is not None and pool._proc.sinks:
            break
        time.sleep(0.02)
    runner.kill_live()
    t.join(timeout=20)
    assert not t.is_alive() and box["res"].note == "stopped" and not runner.LIVE


def test_transports_produce_the_same_artifacts(tmp_path, world, monkeypatch):
    """One iteration and its judge over ACP and as a CLI process per job: identical labels, maps,
    judge results and exported files; the CLI transport starts one process per job."""
    projects = []
    for transport in ("cli", "acp"):
        home = tmp_path / transport
        home.mkdir()
        install(home, monkeypatch.setenv, FAKE_ERROR="0.15", FAKE_ABSTAIN="0.05")
        advanced = {"transport": transport, "workers": 1}
        p = project(home, world, advanced=advanced, labelers=4, max_iters=1)
        log = loop.run(p, 1)
        assert len(log) == 1 and log[0]["label"]["failed"] == 0
        assert all((p.snapshot.out_dir / f).is_file() for f in export.FILES.values())
        assert calls(home) == (4 + 1 if transport == "cli" else 1)
        projects.append(p)

    left, right = projects
    assert left.labels().equals(right.labels())
    assert left.status()["history"] == right.status()["history"]
    for name in ("map_class.npy", "uncertainty.npy"):
        np.testing.assert_array_equal(
            np.load(left.it_dir(0) / name), np.load(right.it_dir(0) / name)
        )
    for name in ("cv.json", "judge.json", "next.json"):
        assert json.loads((left.it_dir(0) / name).read_text()) == json.loads(
            (right.it_dir(0) / name).read_text()
        )
    for name in ("map.tif", "labels.geojson"):
        a, b = (p.snapshot.out_dir / name for p in projects)
        if name == "map.tif":
            with rasterio.open(a) as src, rasterio.open(b) as dst:
                assert src.profile == dst.profile and src.tags() == dst.tags()
                np.testing.assert_array_equal(src.read(), dst.read())
        else:
            assert json.loads(a.read_text()) == json.loads(b.read_text())


def test_permission_requests_are_refused(monkeypatch):
    """The unit server's tools are allowed up front; any other tool the agent asks for is not."""
    proc, sent = acp.Process.__new__(acp.Process), []
    monkeypatch.setattr(proc, "_send", sent.append)
    opts = [{"optionId": k, "kind": k} for k in ("allow_once", "allow_always", "reject_once")]
    proc._answer({"id": 7, "method": "session/request_permission", "params": {"options": opts}})
    assert sent == [
        {
            "jsonrpc": "2.0",
            "id": 7,
            "result": {"outcome": {"outcome": "selected", "optionId": "reject_once"}},
        }
    ]
