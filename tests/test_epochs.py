# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Epochs: the judge runs once every `iters_per_epoch` iterations (0: never); training, mistakes
and uncertain picks still happen every iteration, and the stop rule reads the judge's verdicts
wherever they fall."""

from dira import export, judge, loop, stop
from tests.fixtures.fake_cli import calls, install
from tests.fixtures.synthetic_project import fabricate, project, write_history


def test_judge_runs_on_epoch_ends_only(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = project(tmp_path, world, advanced={"iters_per_epoch": 2}, labelers=3)
    log = loop.run(p, 2)
    assert [r["judge"].get("skipped") for r in log] == [True, None]
    assert log[1]["judge"]["score"] == 5 and calls(tmp_path, "judge") == 1
    assert [t for t, d in p.iterations() if (d / "judge.json").exists()] == [1]
    it0 = p.it_dir(0)  # the unjudged iteration still trained and picked the next batch
    assert (it0 / "oof.parquet").exists() and (it0 / "map_class.npy").exists()
    assert log[0]["next"]["n_explore"] == 0 and len(log[0]["next"]["next_sites"]) == 3
    assert [r["score"] for r in stop.history(p)] == [None, 5]
    report = open(log[1]["export"]["report"]).read()
    assert "judge every 2 iterations" in report and "## Judge, iteration 1: 5/10" in report
    assert "| 0 | " in report and "| None |" not in report  # the unjudged row shows "-"


def test_zero_disables_the_judge(synthetic_project):
    p = synthetic_project
    p.meta["constants"]["iters_per_epoch"] = 0
    assert not judge.due(p) and judge.judge(p) == {"iteration": 0, "skipped": True}
    fabricate(p, n_mistakes=0)
    assert "no judge" in open(export.export(p, 0)["report"]).read()


def test_stop_rule_reads_the_judge_per_epoch(synthetic_project):
    p = synthetic_project
    p.meta["constants"] |= {"max_iters": 20, "n_max": 1000}
    flat = (0.8, 0.2)
    write_history(p, [(*flat, s) for s in (None, 7, None, 7, None, 7)])  # three verdicts in six
    assert stop.stop_check(p)["reason"] == "metrics plateau and judge stable"
    write_history(p, [(*flat, s) for s in (None, 7, None)])  # an export inside an epoch
    report = export.write_report(p, 2, p.root / "report.md").read_text()
    assert "## Judge, iteration 1: 7/10" in report
    write_history(p, [(*flat, s) for s in (None, 7, None, 7, None, 7, None, 9)])
    assert stop.stop_check(p)["reason"] == "metrics plateau but judge still moving"
    write_history(p, [(*flat, s) for s in (None, 7, None, 10, None, 10)])
    assert stop.stop_check(p)["reason"] == "judge scored 10 twice in a row"
    p.meta["constants"]["iters_per_epoch"] = 0
    write_history(p, [(*flat, None)] * 4)
    out = stop.stop_check(p)
    assert out["stop"] and out["reason"] == "metrics plateau (no judge)"
