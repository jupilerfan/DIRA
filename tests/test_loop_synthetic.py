# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Two iterations end to end on the synthetic world with the fake copilot binary."""

import json
import time
from pathlib import Path

import numpy as np

from dira import export, loop
from dira.agents.runner import read_jsonl
from dira.memory import Memory
from dira.project import Project
from tests.fixtures.fake_cli import calls, install

ASK = {"tasks": [{"path": "2", "hint": "find water"}]}


def test_two_iterations_improve_and_resume(synthetic_project, tmp_path, monkeypatch):
    install(
        tmp_path,
        monkeypatch.setenv,
        FAKE_ERROR="0.15",
        FAKE_ABSTAIN="0.05",
        FAKE_ASK=json.dumps(ASK),
        FAKE_REGION="1",
    )
    p = synthetic_project
    t0 = time.time()
    log = loop.run(p, 2)
    wall = time.time() - t0
    assert len(log) == 2 and [r["iteration"] for r in log] == [0, 1]
    it0 = log[0]
    batch = p.k["batch_size"]
    assert len(it0["first"]["sites"]) == batch and list(it0["first"]["tasks"]) == ["Asker"]
    assert it0["label"]["n"] == batch and it0["label"]["failed"] == 0
    assert it0["label"]["labeled"] + it0["label"]["abstained"] == batch
    assert it0["train"]["changed"] is None and log[1]["train"]["changed"] is not None
    nx = it0["sample"]
    assert nx["stop"] is False and nx["n_region"] == 1 and nx["tasks"]["Asker"]
    assert nx["n_relabel"] == len(nx["tasks"].get("Disputed", []))
    assert len(nx["next_sites"]) == batch - 1
    s1 = log[1]["label"]
    assert s1["n"] == batch and s1["found"] == 1  # one labeler searched the region and pinned
    assert s1["relabeled"] == nx["n_relabel"] and s1["unlocated"] == 0
    for t in range(2):
        d = p.root / "iterations" / f"{t:03d}"
        for f in (
            "labels.parquet",
            "train.json",
            "map_class.npy",
            "uncertainty.npy",
            "stop.json",
            "next.json",
            "label_summary.json",
        ):
            assert (d / f).exists(), f"{t} {f}"
        assert not (d / "oof.parquet").exists() and not (d / "judge.json").exists()
    m = Memory(p.root)
    st = m.state()
    open_ = m.tasks("open", st=st)
    assert p.iteration == 2 and len(open_) == batch and all(x.iteration == 2 for x in open_)
    assert {x.kind for x in m.records(st)} == {"brief", "note", "label"}
    assert it0["label"]["unclaimed"] == 0
    prog = p.read_progress()
    assert prog["iterations_done"] == 2 and prog["finished"] is True
    out_dir = Path(p.meta["out_dir"])
    assert all((out_dir / f).exists() for f in export.FILES.values())
    assert '"stage": "ask"' in (out_dir / "diagnostics.html").read_text()
    assert log[1]["export"]["iteration"] == 1
    # the fake's errors are seeded by unit, so the run is deterministic: the map recovers truth
    truth = np.load(Path(p.meta["image"]).with_name("truth.npy")).reshape(-1)
    mc = np.load(p.root / "iterations" / "001" / "map_class.npy")
    assert (mc == truth).mean() > 0.6
    ledger = read_jsonl((p.root / "ledger.jsonl"))
    assert {e["stage"] for e in ledger} == {"label", "ask"} and calls(tmp_path, "ask") == 2
    assert p.tokens()["input"] > 0
    n_calls = calls(tmp_path)
    before = p.labels()
    p2 = Project(p.root)
    p2.meta["iteration"] = 1
    p2.save()
    from dira.label import label

    out = label(p2)  # every task due by iteration 1 is done: no new call, nothing changes
    assert calls(tmp_path) == n_calls and out["n"] == 0
    assert p2.labels().equals(before)
    assert wall < 90, wall
