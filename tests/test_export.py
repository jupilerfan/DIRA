# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rasterio

from dira import domain, export
from dira import labels as lab
from tests.fixtures.synthetic_run import fabricate


def test_export_writes_the_map_the_labels_and_a_report(synthetic_run):
    p = synthetic_run
    out_dir = Path(p.meta["out_dir"])
    before = export.export(p)
    assert "map" not in before and lab.load(before["labels"]).empty
    assert "labels: 0" in Path(before["report"]).read_text()
    df = fabricate(p, n_disagreements=3)
    res = export.export(p, 0)
    assert {f.name for f in out_dir.iterdir()} == set(export.FILES.values())
    ds = p.pipeline.dataset
    with rasterio.open(res["map"]) as src:
        assert src.count == 2 and src.nodata == 255 and src.crs == ds.crs
        assert src.width == src.height == 64 and src.transform == p.layout.transform
        code, conf = src.read(1), src.read(2)
        assert src.colormap(1)[0][:3] and "class code" in src.descriptions[0]
        assert json.loads(src.tags()["classes"]) == p.pipeline.classes
    assert code.max() < 4 and conf.max() <= 100
    assert (code.reshape(-1) == domain.classes_of(np.load(p.it_dir(0) / "probs.npy"))).all()
    got = lab.load(res["labels"])
    assert list(got["label"]) == list(df["label"]) and list(got["job"]) == list(df["job"])
    assert [g.wkt for g in got["geometry"]] == [g.wkt for g in df["geometry"]]
    geo = json.loads(pq.read_schema(res["labels"]).metadata[b"geo"])
    assert geo["primary_column"] == "geometry" and "crs" not in geo["columns"]["geometry"]
    report = Path(res["report"]).read_text()
    assert "| iteration |" in report and export.CHANGE_NOTE in report
    assert "map.tif" in report and "labels.parquet" in report and "tokens:" in report
    assert res["iteration"] == 0 and res["out_dir"] == str(out_dir)
