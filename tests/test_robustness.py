# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A stack's `view` tag names the default step, and an iteration without labels does not end a
run."""

import json

import numpy as np
import pandas as pd

from dira import export, judge, meta, read, train
from dira import next as next_
from dira.memory import Memory
from dira.raster import RasterDataset
from tests.fixtures import rasters


def test_view_tag_names_the_default_step(tmp_path):
    path = rasters.stack(tmp_path / "st.tif", tags={"view": "d0"})
    ds = RasterDataset(path, cache_dir=tmp_path / "cache")
    assert ds.times == ["d0", "d1", "d2"] and ds.view_time() == 0  # d1 is the clearest
    plain = RasterDataset(rasters.stack(tmp_path / "p.tif"), cache_dir=tmp_path / "cache")
    assert plain.view_time() == 1
    odd = RasterDataset(
        rasters.stack(tmp_path / "o.tif", tags={"view": "d9"}), cache_dir=tmp_path / "cache"
    )
    assert odd.view_time() == 1  # an unknown step falls back to the clearest


def test_a_wave_without_labels_keeps_the_loop_going(synthetic_project):
    p = synthetic_project
    m = Memory(p.root)
    tid = m.add("seed", "1/1/1", "system", 0, unit=650, meta={"cell": 1})
    m.pick([tid], "j0_00")
    m.done(tid, "j0_00", "label: unknown (low). fake abstain")
    p.write_labels(
        pd.DataFrame(
            {
                "unit": [650],
                "label": [-1],
                "confidence": ["low"],
                "reason": ["abstain"],
                "iteration": [0],
                "dropped": [False],
                "job": ["j0_00"],
            }
        )
    )
    out = train.train(p)
    assert out["n_labels"] == 0 and out["degenerate"] and out["cv_f1"] is None
    it = p.it_dir(0)
    assert (np.load(it / "map_class.npy") == -1).all() and len(
        pd.read_parquet(it / "oof.parquet")
    ) == 0
    rows = meta.describe(p, [7, 9])  # no student: sites without model hints
    assert all("predicted" not in r for r in rows) and rows[0]["labels_in_cell"] == 0
    p.write_labels(
        pd.DataFrame(
            {
                c: []
                for c in ("unit", "label", "confidence", "reason", "iteration", "dropped", "job")
            }
        )
    )
    assert meta.describe(p, [7])[0]["labels_in_cell"] == 0  # an iteration whose jobs all failed
    p.meta["constants"]["iters_per_epoch"] = 0
    assert judge.judge(p)["skipped"]
    nx = next_.next(p)
    assert not nx["stop"] and nx["n_mistakes"] == 0 and len(nx["uncertain"]) == p.k["batch_size"]
    assert not any(np.isin(nx["uncertain"], [650]))
    exported = export.export(p, 0)
    assert json.loads((p.root / "project.json").read_text())["iteration"] == 1
    report = open(exported["report"]).read()
    assert "| 0 | 0 |" in report


def test_fixed_patch_of_a_stack_is_a_sheet_of_spread_steps(tmp_path):
    path = rasters.stack(tmp_path / "st.tif", n_times=8, tags={"view": "d4"})
    ds = RasterDataset(path, cache_dir=tmp_path / "cache")
    u = int(ds.units_in([c["id"] for c in ds.cells])[50])
    assert read.patch_rows(ds, u) == [0, 2, 4, 7]  # four steps over the series, the view kept
    caption, png = read.patch(ds, u, 4 * ds.unit_m)
    assert "steps left to right" in caption and "Step 5 (d4)" in caption
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(png))
    assert im.width > read.OUT_PX and im.height > read.OUT_PX  # a 2 x 2 sheet
    short = RasterDataset(rasters.stack(tmp_path / "s3.tif"), cache_dir=tmp_path / "cache")
    assert read.patch_rows(short, u) == [0, 1, 2]  # every step of a short series
