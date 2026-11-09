# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Ingesting labeler results: a finished job survives a crash between its task being marked
done and its label and cost reaching disk."""

import json
from dataclasses import asdict

import pandas as pd
import pytest

from dira import label
from dira.agents.runner import Result
from dira.core import place
from dira.memory import Memory
from dira.project import Project


def _at(p, i: int) -> tuple[float, float]:
    """The place of map pixel `i` of the run's layout."""
    return place(*p.layout.places([i])[0])


def test_done_task_with_unaccounted_result_is_ingested_on_resume(synthetic_project, monkeypatch):
    p = synthetic_project
    mem = Memory(p.root)
    tid = mem.add("label", "", "system", 0, at=_at(p, 0))
    mem.claim(tid, "j0_00")
    job = p.it_dir() / "runs" / "label" / "j0_00"
    job.mkdir(parents=True)
    res = Result(True, {"label": p.meta["classes"][0], "confidence": "high", "reason": "r"}, 0.25)
    (job / "result.json").write_text(json.dumps(asdict(res)))

    def crash(self, df):
        raise OSError("killed before the labels commit")

    with monkeypatch.context() as m:
        m.setattr(Project, "write_labels", crash)
        with pytest.raises(OSError):
            label.label(p)
    assert mem.tasks()[0].status == "done" and p.labels().empty and p.spent_usd() == 0

    out = label.label(Project(p.root))
    assert out["n"] == 1 and out["labeled"] == 1
    labels = p.labels()
    assert list(labels["job"]) == ["j0_00"] and labels["label"].tolist() == [0]
    assert p.spent_usd() == 0.25 and p.accounted_jobs() == {"j0_00"}

    again = label.label(Project(p.root))
    assert again["n"] == 0 and len(p.labels()) == 1 and p.spent_usd() == 0.25


def test_a_label_a_client_set_during_the_iteration_outranks_the_labeler(synthetic_project):
    p = synthetic_project
    mem = Memory(p.root)
    for i, job in ((0, "j0_00"), (1, "j0_01")):
        tid = mem.add("label", "", "system", 0, at=_at(p, i))
        mem.claim(tid, job)
        run = p.it_dir() / "runs" / "label" / job
        run.mkdir(parents=True)
        res = Result(
            True, {"label": p.meta["classes"][0], "confidence": "high", "reason": "r"}, 0.1
        )
        (run / "result.json").write_text(json.dumps(asdict(res)))
    user = {
        "lon": _at(p, 0)[0],
        "lat": _at(p, 0)[1],
        "label": 1,
        "confidence": "high",
        "reason": "Set by the user.",
        "iteration": 0,
        "dropped": False,
        "job": "user",
        "answer": p.meta["classes"][1],
    }
    p.write_labels(pd.DataFrame([user]))
    label.label(p)
    live = p.labels().query("~dropped")
    got = {(place(a, b), j) for a, b, j in zip(live["lon"], live["lat"], live["job"])}
    assert got == {(_at(p, 0), "user"), (_at(p, 1), "j0_01")}


def _answered(p, i: int, job: str, answer: str) -> None:
    mem = Memory(p.root)
    tid = next((x.id for x in mem.tasks() if x.at == _at(p, i)), None)
    if tid is None:
        tid = mem.add("label", "", "system", p.iteration, at=_at(p, i))
    else:
        mem.reopen(tid, p.iteration, {})
    mem.claim(tid, job)
    run = p.it_dir() / "runs" / "label" / job
    run.mkdir(parents=True)
    res = Result(True, {"label": answer, "confidence": "high", "reason": answer}, 0.1)
    (run / "result.json").write_text(json.dumps(asdict(res)))


def test_the_newest_class_at_a_place_wins_and_older_labels_stay_as_history(synthetic_project):
    p = synthetic_project
    water, forest = p.meta["classes"][:2]
    for unit, job in ((0, "j0_00"), (1, "j0_01")):
        _answered(p, unit, job, water)
    label.label(p)
    p.meta["iteration"] = 1
    _answered(p, 0, "j1_00", forest)  # back at a labeled place: a new class replaces the label
    _answered(p, 1, "j1_01", "unknown")  # an unknown answer leaves the label as it was
    out = label.label(p)
    assert out["relabeled"] == 2 and out["labeled"] == 1 and out["abstained"] == 1
    rows = p.labels()
    pos = {_at(p, 0): 0, _at(p, 1): 1}
    cols = (rows[c] for c in ("lon", "lat", "iteration", "label", "dropped"))
    got = sorted((pos[place(a, b)], int(t), int(c), bool(d)) for a, b, t, c, d in zip(*cols))
    assert got == [(0, 0, 0, True), (0, 1, 1, False), (1, 0, 0, False), (1, 1, -1, False)]
    assert sorted(p.active_labels()["label"]) == [0, 1]


@pytest.mark.parametrize("runner", ["copilot", "claude", "codex"])
def test_resume_numbers_new_jobs_after_the_highest_existing_index(
    synthetic_project, tmp_path, monkeypatch, runner
):
    from tests.fixtures.fake_cli import install

    p = synthetic_project
    p.settings["runner"] = runner
    install(tmp_path, monkeypatch.setenv, cli=runner)
    water = p.meta["classes"][0]
    for i, job in ((0, "j0_00"), (1, "j0_01"), (2, "j0_03")):
        _answered(p, i, job, water)
    mem = Memory(p.root)
    mem.add("label", "", "system", 0, at=_at(p, 3))
    mem.add("label", "", "system", 0, meta={"hint": "find a site"})
    out = label.label(p)
    assert out["n"] == 5 and out["failed"] == 0 and out["unlocated"] == 0
    assert set(p.labels()["job"]) == {"j0_00", "j0_01", "j0_03", "j0_04", "j0_05"}
    assert p.accounted_jobs() == set(p.labels()["job"])
    again = label.label(Project(p.root))
    assert again["n"] == 0 and len(p.labels()) == 5


def test_labelers_that_never_reach_the_tool_server_stop_the_run(tmp_path, world, monkeypatch):
    """Labelers that answer without a tool call (the CLI lost its MCP tools) fail; a whole
    iteration of them raises instead of leaving the run to retry a growing batch every iteration."""
    from dira import loop
    from tests.fixtures.fake_cli import install
    from tests.fixtures.synthetic_project import project

    p = project(tmp_path, world)
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="blind")
    with pytest.raises(RuntimeError, match="reached the tool server"):
        loop.iterate(p)
    assert len(p.labels()) == 0 and p.iteration == 0


def test_the_pipelines_annotator_sets_the_instructions_the_schema_and_the_saved_rows(
    synthetic_project, tmp_path, monkeypatch
):
    from dira.annotator import Classify
    from tests.fixtures.fake_cli import install

    class Edges(Classify):
        schema = {**Classify.schema, "title": "edges"}

        def instructions(self, pipeline):
            return "Classes: edge, or unknown.\n"

        def ingest(self, pipeline, res, lon, lat, iteration, run_dir):
            rows, _ = super().ingest(pipeline, res, lon, lat, iteration, run_dir)
            assert (rows[0]["lon"], rows[0]["lat"]) == (lon, lat)
            return [{**rows[0], "reason": "edges"}], f"edges at {lon:.5f}"

    p = synthetic_project
    p.settings["runner"] = "copilot"
    install(tmp_path, monkeypatch.setenv, cli="copilot")
    monkeypatch.setattr(p.pipeline, "annotator", Edges())
    lon, lat = _at(p, 3)
    Memory(p.root).add("label", "", "system", 0, at=(lon, lat))
    assert label.label(p)["failed"] == 0
    prompt = (p.it_dir() / "runs" / "label" / "j0_00" / "prompt.md").read_text()
    assert "# What to answer\nClasses: edge, or unknown.\n\n# How to work" in prompt
    assert "answer the class you see" not in prompt and '"title": "edges"' in prompt
    assert p.labels()["reason"].tolist() == ["edges"]
    assert Memory(p.root).tasks()[0].events[-1]["text"] == f"edges at {lon:.5f}"


def test_an_annotator_that_saves_no_row_stops_the_run(synthetic_project, tmp_path, monkeypatch):
    from dira.annotator import Classify
    from tests.fixtures.fake_cli import install

    class Nothing(Classify):
        def ingest(self, pipeline, res, lon, lat, iteration, run_dir):
            return [], "nothing here"

    p = synthetic_project
    p.settings["runner"] = "copilot"
    install(tmp_path, monkeypatch.setenv, cli="copilot")
    monkeypatch.setattr(p.pipeline, "annotator", Nothing())
    Memory(p.root).add("label", "", "system", 0, at=_at(p, 3))
    with pytest.raises(ValueError, match="Nothing.ingest gave no label rows"):
        label.label(p)
    assert Memory(p.root).tasks()[0].status != "done"
