# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Two iterations end to end on the synthetic world with the fake copilot binary."""

import json
import time
from pathlib import Path

import numpy as np

from dira import Layout, check, config, export, loop, pipelinefile, summary
from dira.agents.runner import read_jsonl
from dira.core import place
from dira.memory import Memory
from dira.project import Project
from tests.conftest import make_project_dir
from tests.fixtures.fake_cli import calls, install

ASK = {"tasks": [{"path": "2", "hint": "find water"}]}


def places_of(ds, pixels) -> list[list[float]]:
    """The places of map pixels (flat ids on a `unit_m` layout), as the loop keys them."""
    lay = Layout.over(ds.crs, ds.bounds, ds.unit_m)
    return [list(place(*x)) for x in lay.places(pixels)]


def test_two_iterations_improve_and_resume(synthetic_project, tmp_path, monkeypatch):
    install(
        tmp_path,
        monkeypatch.setenv,
        FAKE_ERROR="0.15",
        FAKE_ABSTAIN="0.05",
        FAKE_ASK=json.dumps(ASK),
    )
    p = synthetic_project
    t0 = time.time()
    log = loop.run(p, 2)
    wall = time.time() - t0
    assert len(log) == 2 and [r["iteration"] for r in log] == [0, 1]
    it0 = log[0]
    batch = p.settings["batch_size"]
    assert len(it0["first"]["sites"]) == batch and list(it0["first"]["tasks"]) == ["Asker"]
    assert it0["label"]["n"] == batch and it0["label"]["failed"] == 0
    assert it0["label"]["labeled"] + it0["label"]["abstained"] == batch
    assert it0["train"]["changed"] is None and log[1]["train"]["changed"] is not None
    nx = it0["sample"]
    assert not it0["stop"]["stop"] and nx["n_region"] == 1 and nx["tasks"]["Asker"]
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
    prog = p.read_progress()
    assert prog["iterations_done"] == 2 and prog["finished"] is True
    out_dir = Path(p.meta["out_dir"])
    assert all((out_dir / f).exists() for f in export.FILES.values())
    assert '"stage": "ask"' in (out_dir / "diagnostics.html").read_text()
    assert log[1]["export"]["iteration"] == 1
    labeled = p.root / "iterations" / "002"  # iteration 2 labeled, its map still training
    labeled.mkdir()
    (labeled / "label_summary.json").write_text(json.dumps({"total_labels": 99}))
    now = summary.latest(p)
    assert now is not None and now["iteration"] == 1 and now["changed"] is not None
    # the fake's errors are seeded by place, so the run is deterministic: the map recovers truth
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


def test_a_run_without_trainer_labels_its_sites_in_batches_and_stops(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    ds = pipelinefile.load_pipeline(make_project_dir(tmp_path / "plain", world)).dataset
    pts = places_of(ds, [5, 700, 2000])
    sites = [pts[0], *pts] + [[0.0, 0.0]]  # a repeat, one off the region
    cfg = make_project_dir(tmp_path / "dira", world, sites=sites, labelers=2)
    rep = check.check(cfg)
    assert rep["ok"] and rep["sites"] == {"given": 5, "places": 3}
    assert "Sites" not in rep["untested"]
    assert rep["pipeline"]["trainer"] is None and "encoder" not in rep["timings"]
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    log = loop.run(p, 3)
    assert len(log) == 2 and log[0]["first"]["sites"] == pts[:2]  # a batch is 2 labelers
    assert log[0]["sample"]["next_sites"] == pts[2:] and not log[0]["stop"]["stop"]
    assert log[1]["stop"]["stop"] and "returned no pick" in log[1]["stop"]["reason"]
    assert sorted(p.labels()[["lon", "lat"]].values.tolist()) == sorted(pts)
    assert "train" not in log[0]
    prompt = next(p.root.glob("iterations/000/runs/label/*/prompt.md")).read_text()
    assert prompt.startswith("Correctly annotate one task for ") and " map" not in prompt
    assert not list(p.root.glob("iterations/*/train.json"))
    out = Path(p.meta["out_dir"])
    assert not (out / export.FILES["map"]).exists() and (out / export.FILES["labels"]).exists()
    assert "makes no map" in (out / export.FILES["report"]).read_text()
    more = [*sites, *places_of(ds, [1500])]
    again = make_project_dir(tmp_path / "again", world, sites=more, continue_from=str(p.root))
    loop.create(again.run_root, again)
    log = loop.run(Project(again.run_root), 3)  # the imported labels stand in for their sites
    assert log[0]["first"]["sites"] == places_of(ds, [1500]) and log[0]["label"]["labeled"] == 1
    assert len(log) == 1 and log[0]["stop"]["stop"]
    small = config.trial(cfg, labelers=1)  # a trial's batch is its own labelers
    loop.create(small.run_root, small)
    log = loop.run(Project(small.run_root), 3)
    assert [r["label"]["n"] for r in log] == [1, 1] and log[1]["stop"]["stop"]
    tight = make_project_dir(tmp_path / "tight", world, sites=sites, labelers=1, max_iters=2)
    assert any("labels at most 1 a round" in w for w in check.check(tight)["warnings"])


def test_a_run_without_trainer_labels_its_failed_sites_again(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    ds = pipelinefile.load_pipeline(make_project_dir(tmp_path / "plain", world)).dataset
    cfg = make_project_dir(tmp_path / "dira", world, sites=places_of(ds, [5, 700]))
    loop.create(cfg.run_root, cfg)
    monkeypatch.setenv("FAKE_MODE", "error")
    log = loop.run(Project(cfg.run_root), 1)
    assert log[0]["label"]["failed"] == 2 and not log[0]["stop"]["stop"]
    assert not log[0]["sample"]["tasks"]  # the failed sites are open tasks, not picked again
    monkeypatch.setenv("FAKE_MODE", "ok")
    log = loop.run(Project(cfg.run_root), 3)
    assert len(log) == 1 and log[0]["label"]["labeled"] == 2 and log[0]["stop"]["stop"]
