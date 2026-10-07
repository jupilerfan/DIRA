# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Judge panels are quadtree views at distinct zooms in distinct blocks, tiled into one sheet."""

import numpy as np
from PIL import Image

from dira import judge, quadtree
from dira.agents import prompts
from tests.fixtures.synthetic_project import fake_iteration


def test_panels_are_distinct_views_and_tile_into_a_sheet(synthetic_project, tmp_path):
    p = synthetic_project
    units = np.arange(0, 400, 40)
    fake_iteration(p, 0, units, [0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    panels = judge.pick_panels(p, 0)
    metas = [judge.panel_meta(p, x) for x in panels]
    assert len(panels) == p.k["n_panels"] and len({m["block"] for m in metas}) == len(panels)
    assert {m["zoom"] for m in metas} <= set(range(2, quadtree.depth(p.pipeline.dataset.side) + 1))
    assert judge.pick_panels(p, 1) != panels  # fresh draws per iteration
    paths = judge.render_panels(p, panels, metas, tmp_path / "panels", 0)
    assert all(path.exists() for path in paths)
    sheet = Image.open(judge.sheet_panels(paths, tmp_path / "panels" / "panels.png"))
    pw, ph = Image.open(paths[0]).size
    assert sheet.size == (2 * pw + 12, 2 * ph + 12)  # a 2x2 grid, no overview


def test_units_across_matches_the_grid(synthetic_project):
    ds = synthetic_project.pipeline.dataset
    for path in ["", "2", "1/4", "3/3/2"]:
        assert quadtree.units_across(ds, path) == quadtree.unit_grid(ds, path).shape[1]


def test_prompt_states_the_grain(synthetic_project):
    pipeline = synthetic_project.pipeline
    text = prompts.judge(pipeline, ["1/2", "3"], [16, 32])
    assert '"1/2" (16 x 16 units)' in text and '"3" (32 x 32 units)' in text
    assert f"one unit of {pipeline.dataset.unit_m:.4g} m" in text
    assert "Do not fault blockiness" in text
    assert len(text.split()) < 400 and "owner's instructions" not in text
    text = prompts.judge(pipeline, ["3"], [32], " Ignore cloud shadows. ")
    assert text.endswith("# The map owner's instructions\nIgnore cloud shadows.")


def test_the_judge_reads_the_owners_instructions_beside_the_brief(synthetic_project):
    p = synthetic_project
    assert judge.instructions(p.project_dir) == ""
    (p.project_dir / judge.INSTRUCTIONS).write_text("Roads count as built.\n")
    assert judge.instructions(p.project_dir) == "Roads count as built."
