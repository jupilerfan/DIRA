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
from dira.memory import Memory
from dira.project import Project


def test_done_task_with_unaccounted_result_is_ingested_on_resume(synthetic_project, monkeypatch):
    p = synthetic_project
    mem = Memory(p.root)
    tid = mem.add("label", "", "system", 0, unit=0)
    mem.pick([tid], "j0_00")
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
    for unit, job in ((0, "j0_00"), (1, "j0_01")):
        tid = mem.add("label", "", "system", 0, unit=unit)
        mem.pick([tid], job)
        run = p.it_dir() / "runs" / "label" / job
        run.mkdir(parents=True)
        res = Result(
            True, {"label": p.meta["classes"][0], "confidence": "high", "reason": "r"}, 0.1
        )
        (run / "result.json").write_text(json.dumps(asdict(res)))
    user = {
        "unit": 0,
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
    live = p.labels().query("~dropped").sort_values("unit")
    assert list(zip(live["unit"], live["job"], strict=True)) == [(0, "user"), (1, "j0_01")]


def test_subclass_answers_are_stored_as_their_class(tmp_path, world):
    from dira import export, loop
    from dira.agents import prompts
    from tests.conftest import make_project_dir

    cfg = make_project_dir(tmp_path / "dira", world, subclasses={"field": ["pasture", "hay"]})
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    pipe = p.pipeline
    assert pipe.codes()["hay"] == pipe.classes.index("field")
    line = "Classes: water, forest, built; for anything else answer one of: pasture, hay, or"
    assert line in prompts.labeler(pipe, "brief")
    mem = Memory(p.root)
    tid = mem.add("label", "", "system", 0, unit=0)
    mem.pick([tid], "j0_00")
    job = p.it_dir() / "runs" / "label" / "j0_00"
    job.mkdir(parents=True)
    res = Result(True, {"label": "Pasture", "confidence": "high", "reason": "grazed"}, 0.1)
    (job / "result.json").write_text(json.dumps(asdict(res)))
    out = label.label(p)
    labels = p.labels()
    assert out["labeled"] == 1 and out["by_class"] == {"field": 1}
    assert labels["label"].tolist() == [pipe.classes.index("field")]
    assert labels["answer"].tolist() == ["Pasture"]
    feature = json.loads(export.write_labels(p, tmp_path / "labels.geojson").read_text())
    props = feature["features"][0]["properties"]
    assert props["class"] == "field" and props["answer"] == "Pasture"


def test_a_correction_replaces_a_label_only_with_another_class():
    held = pd.DataFrame({"unit": [1, 2, 3, 4], "label": [0, 0, 0, 0]})
    new = pd.DataFrame({"unit": [1, 2, 3, 9], "label": [1, -1, 0, -1]})
    kept, fixes = label.corrections(new, {1, 2, 3}, held)
    assert fixes == [1]  # unknown (2) and unchanged (3) keep the held label
    assert kept["unit"].tolist() == [1, 9]  # an abstention at a new site still counts


def test_labelers_that_never_reach_the_unit_server_stop_the_run(tmp_path, world, monkeypatch):
    """Labelers that answer without a tool call (the CLI lost its MCP tools) fail; a whole
    iteration of them raises instead of leaving the run to retry a growing batch every iteration."""
    from dira import loop
    from tests.fixtures.fake_cli import install
    from tests.fixtures.synthetic_project import project

    p = project(tmp_path, world)
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="blind")
    with pytest.raises(RuntimeError, match="reached the unit server"):
        loop.iterate(p)
    assert len(p.labels()) == 0 and p.iteration == 0
