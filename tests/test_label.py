# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
from dataclasses import asdict

import pytest

from dira import label, loop
from dira import labels as lab
from dira.run import Run
from tests.fixtures import center_pick
from tests.fixtures.fake_cli import calls, install
from tests.fixtures.synthetic_run import make_run

SQUARE = [[179, 179], [269, 179], [269, 269], [179, 269]]
BESIDE = [[233, 179], [314, 179], [314, 269], [233, 269]]


def one_pick(p):
    pick = center_pick(p)
    (p.it_dir() / label.PICKS).write_text(json.dumps([asdict(pick)]))
    return pick


def test_a_job_commits_only_when_it_ended_ok_and_labeled_its_pick(
    synthetic_run, tmp_path, monkeypatch
):
    p = synthetic_run
    water, forest = p.pipeline.classes[:2]
    note = {"note": "dirt roads look like field"}
    cases = {
        "j0_00": ([{"shape": [224, 224], "label": water}, note], "committed"),
        "j0_01": ([{"shape": [230, 218], "label": forest}], "committed"),
        "j0_02": ([{"shape": SQUARE, "label": water, "attributes": {"k": 1}}], "committed"),
        "j0_03": ([{"shape": [242, 224], "label": water}, note], "no pick label"),
        "j0_04": ([{"shape": BESIDE, "label": water}], "no pick label"),
        "j0_05": ([{"shape": [224, 224], "note": "not sure"}], "no pick label"),
        "j0_06": ([{"shape": [224, 224], "label": water}, {"label": "unknown"}], "no pick label"),
    }
    draws = {job: items for job, (items, _) in cases.items()}
    install(tmp_path, monkeypatch.setenv, FAKE_DRAW=json.dumps(draws))
    pick = center_pick(p)
    (p.it_dir() / label.PICKS).write_text(json.dumps([asdict(pick)] * len(cases)))
    out = label.label(p)
    assert out["jobs"] == {job: want for job, (_, want) in cases.items()}
    assert not (p.it_dir() / "runs" / "label" / "j0_06" / lab.FILE).exists()
    rows = p.labels()
    assert sorted(set(rows["job"])) == ["j0_00", "j0_01", "j0_02"] and len(rows) == 4
    assert rows["label"].tolist() == [water, None, forest, water]
    assert {g.geom_type for g in rows["geometry"]} == {"Point", "Polygon"}
    assert json.loads(rows["attributes"].iloc[-1]) == {"k": 1}


def test_a_crash_before_the_commit_resumes_without_running_the_job_again(
    synthetic_run, tmp_path, monkeypatch
):
    p = synthetic_run
    p.settings["runner"] = "claude"
    install(tmp_path, monkeypatch.setenv, cli="claude")
    one_pick(p)

    def crash(self):
        raise OSError("killed before the labels commit")

    with monkeypatch.context() as m:
        m.setattr(Run, "labels_lock", crash)
        with pytest.raises(OSError):
            label.label(p)
    assert calls(tmp_path) == 1 and p.labels().empty and p.spent_usd() == 0
    out = label.label(Run(p.root))
    assert calls(tmp_path) == 1 and out["n"] == 1 and out["committed"] == 1
    assert list(p.labels()["job"]) == ["j0_00"] and p.accounted_jobs() == {"j0_00"}
    assert p.spent_usd() == pytest.approx(0.0123)
    again = label.label(Run(p.root))
    assert again == out and len(p.labels()) == 1 and calls(tmp_path) == 1
    assert p.spent_usd() == pytest.approx(0.0123)


FAILURES = {
    "error": ({"FAKE_MODE": "error"}, 60),
    "malformed": ({"FAKE_MODE": "malformed"}, 60),
    "exit": ({"FAKE_EXIT": "1"}, 60),
    "mcpfail": ({"FAKE_MODE": "mcpfail"}, 60),
    "timeout": ({"FAKE_MODE": "sleep"}, 0.2),
}


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failed_job_commits_nothing_and_runs_again_from_scratch_on_resume(
    synthetic_run, tmp_path, monkeypatch, failure
):
    env, timeout_s = FAILURES[failure]
    p = synthetic_run
    install(tmp_path, monkeypatch.setenv, **env)
    p.settings["timeout_s"] = timeout_s
    one_pick(p)
    out = label.label(p)
    assert out["failed"] == 1 and out["committed"] == 0 and p.labels().empty
    monkeypatch.setenv("FAKE_MODE", "ok")
    monkeypatch.setenv("FAKE_EXIT", "0")
    out = label.label(Run(p.root))
    assert out["committed"] == 1 and out["jobs"] == {"j0_00": "committed"}
    rows = p.labels()
    assert list(rows["job"]) == ["j0_00"] and rows["label"].notna().all()
    assert len(lab.load(p.it_dir() / "runs" / "label" / "j0_00" / lab.FILE)) == 1
    jobs = [j for e in p.ledger_entries() for j in e.get("jobs", ())]
    assert jobs == ["j0_00", "j0_00"]


@pytest.mark.parametrize("mode", ["blind", "dead"])
def test_labelers_that_never_reach_the_tool_server_stop_the_run(tmp_path, world, monkeypatch, mode):
    install(tmp_path, monkeypatch.setenv, FAKE_MODE=mode)
    p = make_run(tmp_path, world, labelers=2)
    (p.root / "BRIEF.md").write_text("Fields. " * 20_000, encoding="utf-8")
    with pytest.raises(RuntimeError, match="reached the tool server"):
        loop.iterate(p)
    assert p.labels().empty and p.iteration == 0
    ran = {d.name for d in (p.it_dir() / "runs" / "label").iterdir()}
    assert ran == {"j0_00", "j0_01"} and p.accounted_jobs() == ran
