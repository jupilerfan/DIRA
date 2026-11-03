# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`Dataset.valid`: units without imagery are never sampled, mapped, proposed or scored."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from mcp.server.mcpserver.exceptions import ToolError

from dira import export, meta, read, sample, spatial, train
from dira.memory import Memory
from dira.project import LABEL_COLUMNS
from dira.samplers import Pick
from tests.fixtures.fake_cli import install
from tests.fixtures.synthetic_project import fabricate, project


def _mask(pipeline, keep) -> np.ndarray:
    side = int(pipeline.dataset.side)
    rows, cols = np.divmod(np.arange(pipeline.n_units), side)
    valid = keep(rows, cols)
    pipeline.dataset.valid = valid
    return valid


def test_the_first_batch_and_sampling_stay_on_imaged_units(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = project(tmp_path, world)
    valid = _mask(p.pipeline, lambda r, c: c >= 32)  # the left half has no imagery
    out = sample.first(p)
    assert valid[out["sites"]].all() and len(out["sites"]) == p.k["batch_size"]
    fabricate(p, n_mistakes=5)
    res = sample.sample(p)
    picks = np.array(res["new_sites"], int)
    assert len(picks) and valid[picks].all()


def test_the_model_maps_nothing_off_imagery_and_export_masks_it(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    valid = _mask(pipeline, lambda r, c: (r >= 16) | (c >= 16))  # the top-left tile has no imagery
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


def test_pin_refuses_the_void_and_the_caption_says_so(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    _mask(pipeline, lambda r, c: (r >= 32) | (c >= 32))
    m = Memory(p.root)
    pick = Pick(hint="water")
    (gid,) = meta.post(p, m, [("JudgeSampler", pick)], 0)
    m.pick([gid], "j0_00")
    ex = spatial.Explorer(p, pipeline, m, "j0_00")
    cap, _ = ex.view()
    assert "75% imaged" in cap and "cannot be labeled" in ex.doc(False)
    with pytest.raises(ToolError, match="no imagery"):
        ex.locate(m.state()[gid], 25.0, 25.0)
    ex.view("1/1")
    with pytest.raises(ToolError, match="no imagery"):
        ex.locate(m.state()[gid], 50.0, 50.0)
    ex.view("4")
    assert ex.locate(m.state()[gid], 75.0, 75.0).unit is not None


def test_read_description_is_independent_of_coverage(synthetic_project):
    p = synthetic_project
    ex = spatial.Explorer(p, p.pipeline, Memory(p.root), "j0_00")
    doc = read.tools(p.pipeline.datasets, explorer=ex)["read"].__doc__
    assert "Missing pixels render black." in (doc or "")
    _mask(p.pipeline, lambda r, c: c >= 32)
    assert read.tools(p.pipeline.datasets, explorer=ex)["read"].__doc__ == doc
