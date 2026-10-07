# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A stack's `view` tag names the default step, and an iteration without labels does not end a
run."""

import json

import numpy as np
import pandas as pd

from dira import export, read, sample, train
from dira.memory import Memory
from dira.raster import RasterDataset
from tests.fixtures import rasters


def test_view_tag_names_the_default_step(tmp_path):
    path = rasters.stack(tmp_path / "st.tif", tags={"view": "2024-06-01"})
    ds = RasterDataset(path, cache_dir=tmp_path / "cache")
    assert (
        ds.times == ["2024-06-01", "2024-06-15", "2024-07-01"] and ds.choose_view() == 0
    )  # d1 is the clearest
    plain = RasterDataset(rasters.stack(tmp_path / "p.tif"), cache_dir=tmp_path / "cache")
    assert plain.choose_view() == 1
    odd = RasterDataset(
        rasters.stack(tmp_path / "o.tif", tags={"view": "d9"}), cache_dir=tmp_path / "cache"
    )
    assert odd.choose_view() == 1  # an unknown step falls back to the clearest


def test_a_wave_without_labels_keeps_the_loop_going(synthetic_project):
    p = synthetic_project
    m = Memory(p.root)
    tid = m.add("seed", "1/1/1", "system", 0, unit=650, meta={"tile": "r0c1"})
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
    rows = [p.pipeline.site(u) for u in (7, 9)]  # no student: plain sites
    assert all(set(r) == {"tile", "lat", "lon"} for r in rows)
    p.write_labels(
        pd.DataFrame(
            {
                c: []
                for c in ("unit", "label", "confidence", "reason", "iteration", "dropped", "job")
            }
        )
    )
    assert set(p.pipeline.site(7)) == {"tile", "lat", "lon"}  # jobs all failed
    p.meta["constants"]["iters_per_epoch"] = 0
    assert not p.judged
    nx = sample.sample(p)
    assert not (p.it_dir(0) / "judge.json").exists()
    assert not nx["stop"] and nx["n_reviews"] == 0 and len(nx["new_sites"]) == p.k["batch_size"]
    assert not any(np.isin(nx["new_sites"], [650]))
    exported = export.export(p, 0)
    assert json.loads((p.root / "project.json").read_text())["iteration"] == 1
    report = open(exported["report"]).read()
    assert "| 0 | 0 |" in report


def test_fixed_patch_of_a_stack_is_a_sheet_of_spread_steps(tmp_path):
    path = rasters.stack(tmp_path / "st.tif", n_times=8, tags={"view": rasters.DATES[4]})
    ds = RasterDataset(path, cache_dir=tmp_path / "cache")
    u = int(ds.valid_units[50])
    ll = ds.center(u)
    w = 8 * ds.unit_m
    clear = read.clearest_row(ds, ll, w)
    rows = read.patch_rows(ds, ll, w)  # four steps over the series, the clearest kept
    assert len(rows) == 4 and rows[0] == 0 and rows[-1] == 7 and clear in rows
    caption, png = read.patch(ds, u, 4 * ds.unit_m)
    assert "dates left to right" in caption and (ds.times or [])[clear] in caption
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(png))
    assert im.width > read.OUT_PX and im.height > read.OUT_PX  # a 2 x 2 sheet
    short = RasterDataset(rasters.stack(tmp_path / "s3.tif"), cache_dir=tmp_path / "cache")
    assert read.patch_rows(short, ll, w) == [0, 1, 2]  # every step of a short series
