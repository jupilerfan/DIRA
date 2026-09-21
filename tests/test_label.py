# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Ingesting labeler results: a finished job survives a crash between its task being marked
done and its label and cost reaching disk."""

import json
from dataclasses import asdict

import pytest

from dira import label
from dira.agents.runner import Result
from dira.memory import Memory
from dira.project import Project


def test_done_task_with_unaccounted_result_is_ingested_on_resume(synthetic_project, monkeypatch):
    p = synthetic_project
    mem = Memory(p.root)
    tid = mem.add("seed", "", "system", 0, unit=0)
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
