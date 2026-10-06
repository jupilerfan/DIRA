# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`practice` and `answer_practice` over a pipeline `Practice`, and the `read` allow list they
change: a practice place reads the practice imagery only, never a label, and closes on the
answer; a `site_only` dataset reads at the site only."""

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from dira.agents import prompts
from dira.agents.runner import read_jsonl
from dira.agents.unit_server import job_tools
from dira.dataset import Dataset
from dira.memory import Memory


class Const(Dataset):
    description = "Ones."
    bands = {"v": "one"}
    unit_m = 10.0

    def __init__(self, name: str, site_only: bool = False):
        self.name, self.site_only = name, site_only

    def read(self, lon, lat, width_m, bands=None, times=None, px=None):
        n = px or max(1, round(width_m / self.unit_m))
        return np.ones((1, 1, n, n), np.float32)


class Coach:
    """A `Practice` whose every place is one point; the class is the last one asked for."""

    def __init__(self, ll):
        self.imagery, self.period, self.ll, self.asked = Const("past"), "2024", ll, []

    def find_place(self, classes, rng, avoid):
        self.asked.append((classes, avoid))
        return (*self.ll, classes[-1])


def test_practice_opens_one_place_grades_it_and_closes_it(synthetic_project, tmp_path):
    p = synthetic_project
    ds = p.pipeline.dataset
    site, away = ds.center(5), ds.center(3000)
    coach = Coach(away)
    p.pipeline.practice = coach
    p.pipeline.datasets.append(Const("labels", site_only=True))
    tid = Memory(p.root).add("seed", "", "system", 0, unit=5)
    run_dir = tmp_path / "j0_00"
    run_dir.mkdir()
    fns = job_tools(p, None, run_dir)
    assert set(job_tools(p, None, None)) == set(fns)  # the HTTP server's template offers them too
    read, practice, answer = fns["read"], fns["practice"], fns["answer_practice"]
    assert "Only at your site." in str(read.__doc__) and "Only at a practice place" in str(
        read.__doc__
    )

    with pytest.raises(ToolError, match="claim a task"):
        practice(classes=["water", "field"])
    fns["claim_task"](tasks=[tid])
    with pytest.raises(ToolError, match="two classes"):
        practice(classes=["water", "nope"])
    reply = practice(classes=["Water", "field"])
    assert f"lon {away[0]:.5f}, lat {away[1]:.5f}" in reply and '"past"' in reply
    assert coach.asked == [(["field", "water"], site)]

    assert read(lon=away[0], lat=away[1], dataset="past")
    for other in ({"dataset": "labels"}, {}):  # no label, no current imagery at the place
        with pytest.raises(ToolError, match="practice place"):
            read(lon=away[0], lat=away[1], **other)
    with pytest.raises(ToolError, match="only at an open practice place"):
        read(lon=site[0], lat=site[1], dataset="past")
    assert read(lon=site[0], lat=site[1], dataset="labels")  # the site stays readable
    with pytest.raises(ToolError, match="answer the open practice place"):
        practice(classes=["water", "field"])

    assert answer(label="field", reason="rows").startswith("Wrong: this place was water in 2024")
    with pytest.raises(ToolError, match="no practice place is open"):
        answer(label="water", reason="again")
    with pytest.raises(ToolError, match="only at an open practice place"):
        read(lon=away[0], lat=away[1], dataset="past")
    with pytest.raises(ToolError, match="at your site"):  # `at` on, but labels are site-only
        read(lon=away[0], lat=away[1], dataset="labels")
    assert read(lon=away[0], lat=away[1])  # an ordinary point again

    practice(classes=["water", "field"])
    assert answer(label="water", reason="dark").startswith("Right")
    log = read_jsonl(run_dir / "practice.jsonl")
    assert [r["op"] for r in log] == ["draw", "answer", "draw", "answer"]
    assert log[0]["truth"] == "water" and [r["correct"] for r in log[1::2]] == [False, True]
    tools = (run_dir / "tools.jsonl").read_text()
    assert '"truth"' not in tools  # the class lives only in practice.jsonl

    p.k["ablation"]["practice"] = False
    assert not {"practice", "answer_practice"} & set(job_tools(p, None, run_dir))
    rule = "`practice` with them"
    assert rule in prompts.labeler(p.pipeline, "B", practice=True)
    assert rule not in prompts.labeler(p.pipeline, "B")
