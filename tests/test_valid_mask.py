# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`Dataset.valid`: units without imagery are never sampled, mapped, proposed, judged or scored."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from mcp.server.mcpserver.exceptions import ToolError

from dira import export, judge, loop, meta, quadtree, read, spatial, train
from dira.memory import Memory
from dira.next import next as next_step
from dira.project import LABEL_COLUMNS
from dira.samplers import seed
from tests.fixtures.fake_cli import install
from tests.fixtures.synthetic_project import fabricate, project


def _mask(pipeline, keep) -> np.ndarray:
    side = int(pipeline.dataset.side)
    rows, cols = np.divmod(np.arange(pipeline.n_units), side)
    valid = keep(rows, cols)
    pipeline.dataset.valid = valid
    return valid


def test_seed_and_sampling_stay_on_imaged_units(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = project(tmp_path, world)
    valid = _mask(p.pipeline, lambda r, c: c >= 32)  # the left half has no imagery
    out = loop.seed(p)
    assert valid[out["sites"]].all() and len(out["sites"]) == p.k["batch_size"]
    assert all(len(p.pipeline.units_in(c)) for c in out["cells"])
    fabricate(p, n_mistakes=5)
    res = next_step(p)
    picks = np.array(res["uncertain"], int)
    assert len(picks) and valid[picks].all()
    opened = set()
    for salt in range(30):
        opened |= set(seed.open_cells(p, 3, p.rng(salt=salt)))
    assert all(len(p.pipeline.units_in(c)) for c in opened)


def test_student_maps_nothing_off_imagery_and_export_masks_it(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    valid = _mask(pipeline, lambda r, c: (r >= 16) | (c >= 16))  # the top-left cell has no imagery
    rng = np.random.default_rng(0)
    units = rng.choice(np.flatnonzero(valid), 40, replace=False)
    rows = [
        dict(zip(LABEL_COLUMNS, [int(u), int(u % 4), "high", "", 0, False, "j"])) for u in units
    ]
    p.write_labels(pd.DataFrame(rows))
    out = train.train(p)
    mc = np.load(p.it_dir(0) / "map_class.npy")
    unc = np.load(p.it_dir(0) / "uncertainty.npy")
    assert (mc[~valid] == -1).all() and (mc[valid] >= 0).all()
    assert np.isnan(unc[~valid]).all() and np.isfinite(unc[valid]).all()
    assert abs(sum(out["class_shares"].values()) - 1.0) < 1e-3 and np.isfinite(
        out["mean_uncertainty"]
    )
    res = export.export(p, 0)
    with rasterio.open(res["map"]) as src:
        code, conf = src.read(1), src.read(2)
        assert src.nodata == 255 and src.count == 2 and src.crs == pipeline.dataset.crs
    assert (code[:16, :16] == 255).all() and (conf[:16, :16] == 255).all()  # the void is nodata
    assert (code[16:, :] < 4).all() and (conf[16:, :] <= 100).all()


def test_despeckle_ignores_and_keeps_the_void():
    g = np.full((5, 5), -1)
    g[2, 2] = 3  # one imaged unit surrounded by nothing keeps its class
    assert train.despeckle_3x3(g.reshape(-1), 5)[12] == 3
    g = np.full((5, 5), 2)
    g[2, 2] = -1  # a hole in a mapped area stays a hole
    assert train.despeckle_3x3(g.reshape(-1), 5)[12] == -1
    g[2, 2] = 0  # a real speckle still flips
    assert train.despeckle_3x3(g.reshape(-1), 5)[12] == 2


def test_judge_panels_prefer_imaged_views(synthetic_project):
    p = synthetic_project
    ds = p.pipeline.dataset
    _mask(p.pipeline, lambda r, c: (r >= 32) | (c >= 32))  # the whole quadrant 1 is void
    for t in range(3):
        for path in judge.pick_panels(p, t):
            assert quadtree.imaged_share(ds, path) >= judge.PANEL_COVER
    assert quadtree.imaged_share(ds, "1") == 0.0 and quadtree.imaged_share(ds, "4") == 1.0
    _mask(p.pipeline, lambda r, c: (r >= 56) & (c >= 56))  # one leaf imaged: fallback still answers
    assert len(judge.pick_panels(p, 0)) == p.k["n_panels"]


def test_pin_refuses_the_void_and_the_caption_says_so(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    _mask(pipeline, lambda r, c: (r >= 32) | (c >= 32))
    m = Memory(p.root)
    p.meta["iteration"] = -1  # explore tasks are posted for the next iteration
    (gid,) = meta.post_explore(p, m, [{"task": "water", "path": ""}])
    p.meta["iteration"] = 0
    m.pick([gid], "j0_00")
    ex = spatial.Explorer(p, pipeline, m, "j0_00")
    cap, _ = ex.view()
    assert "75% imaged" in cap and "without imagery" in ex.doc()
    with pytest.raises(ToolError, match="no imagery"):
        ex.locate(m.state()[gid], 25.0, 25.0)
    ex.view("1/1")
    with pytest.raises(ToolError, match="no imagery"):
        ex.locate(m.state()[gid], 50.0, 50.0)
    ex.view("4")
    assert ex.locate(m.state()[gid], 75.0, 75.0).unit is not None


def test_describe_skips_the_void(synthetic_project):
    p = synthetic_project
    assert "without imagery" not in read.describe(p.pipeline.datasets)
    _mask(p.pipeline, lambda r, c: c >= 32)
    assert "without imagery" in read.describe(p.pipeline.datasets)
