# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Two iterations end to end on the synthetic world with the fake copilot binary."""

import time
from pathlib import Path

import numpy as np

from dira import export, loop, sample
from dira.agents.runner import read_jsonl
from dira.core import read_json
from dira.memory import Memory
from dira.project import Project
from dira.samplers.judge import JudgeSampler
from tests.fixtures.fake_cli import calls, install


def test_two_iterations_improve_and_resume(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_ERROR="0.15", FAKE_ABSTAIN="0.05")
    p = synthetic_project
    t0 = time.time()
    log = loop.run(p, 2)
    wall = time.time() - t0
    assert len(log) == 2 and [r["iteration"] for r in log] == [0, 1]
    it0 = log[0]
    batch = p.k["batch_size"]
    assert it0["label"]["n"] == batch and it0["label"]["failed"] == 0
    assert it0["label"]["labeled"] + it0["label"]["abstained"] == batch
    scores = [read_json(p.it_dir(t) / "judge.json")["score"] for t in (0, 1)]
    assert scores == [5, 6]
    cap = round(p.k["similarity_uncertainty_split"] * batch)
    nx = it0["sample"]
    assert nx["stop"] is False and nx["n_mistakes"] == min(it0["train"]["n_mistakes"], cap)
    assert len(nx["new_cells"]) == 3 and len(nx["next_sites"]) == batch
    assert log[1]["label"]["n"] == batch  # one job per task: mistakes and uncertain sites alike
    s1 = log[1]["label"]
    to_correct = s1["reviewed"] - s1["defended"]
    assert s1["reviewed"] == nx["n_mistakes"] and s1["corrected"] <= to_correct
    assert s1["unreviewed"] == 0 and s1["refilled"] <= s1["defended"]
    assert s1["defended"] >= 1 and s1["refilled"] >= 1  # the sample step ranked spare sites
    assert nx["spare"]["kind"] == "uncertain" and not set(nx["spare"]["units"]) & set(
        nx["next_sites"]
    )
    unlabeled = (s1["defended"] - s1["refilled"]) + (to_correct - s1["corrected"])
    assert s1["labeled"] + s1["abstained"] == batch - unlabeled
    for t in range(2):
        d = p.root / "iterations" / f"{t:03d}"
        for f in (
            "labels.parquet",
            "cv.json",
            "oof.parquet",
            "map_class.npy",
            "uncertainty.npy",
            "judge.json",
            "stop.json",
            "next.json",
            "label_summary.json",
        ):
            assert (d / f).exists(), f"{t} {f}"
        assert len(list((d / "panels").glob("panel_*.png"))) == 4
    m = Memory(p.root)
    st = m.state()
    open_ = m.tasks("open", st=st)
    assert p.iteration == 2 and len(open_) == batch and all(x.iteration == 2 for x in open_)
    posted = [h for x in m.tasks(st=st) for h in x.history if not h["meta"].get("mistake")]
    iters = [h["iteration"] for h in posted]  # a defended job's new site is not a posted task
    assert it0["label"]["unclaimed"] == 0 and sum(t < 2 for t in iters) == 2 * batch
    judge = [x for x in m.of_kind("judge", st) if x.path == ""]
    assert len(judge) == 2 and "improve:" in judge[-1].text
    prog = p.read_progress()
    assert prog["iterations_done"] == 2 and prog["finished"] is True
    out_dir = Path(p.meta["out_dir"])
    assert all((out_dir / f).exists() for f in export.FILES.values())
    assert "1/judge" in (out_dir / "diagnostics.html").read_text()
    assert log[1]["export"]["iteration"] == 1
    # the fake's errors are seeded by unit, so the run is deterministic: the map recovers truth
    truth = np.load(Path(p.meta["image"]).with_name("truth.npy")).reshape(-1)
    mc = np.load(p.root / "iterations" / "001" / "map_class.npy")
    assert (mc == truth).mean() > 0.6
    ledger = read_jsonl((p.root / "ledger.jsonl"))
    assert {e["stage"] for e in ledger} == {"label", "judge"}
    pool = p.pool()  # the run's Copilot process is replaced after every wave (`recycle`)
    assert pool is not None
    pid = pool.process().pid
    pool.recycle()
    assert pool.process().pid != pid and not pool.killed()
    n_calls = calls(tmp_path)
    (p.root / "iterations" / "001" / "runs" / "judge" / "result.json").unlink()
    before = p.labels()
    p2 = Project(p.root)
    p2.meta["iteration"] = 1
    p2.save()
    from dira.label import label

    out = label(p2)  # every task due by iteration 1 is done: no new call, nothing changes
    assert calls(tmp_path) == n_calls and out["n"] == 0 and out["corrected"] == 0
    assert p2.labels().equals(before) and s1["corrected"] >= 1
    n_records = len(m.state())
    ctx = sample.context(p2)  # judge.json stands in: no new job, no second set of records
    again = JudgeSampler().pick(ctx, np.array([], dtype=int), p2.k["batch_size"])
    assert again == [] and read_json(p2.it_dir(1) / "judge.json")["score"] == 6  # no tasks posted
    assert calls(tmp_path) == n_calls and len(m.state()) == n_records
    assert wall < 90, wall
