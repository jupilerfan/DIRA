# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""map.tif, labels.geojson, report.md and diagnostics.html from a fabricated iteration."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from dira import export, loop
from dira.project import Project
from dira.train import train
from tests.conftest import make_project_dir
from tests.fixtures.parts import make_world
from tests.fixtures.synthetic_project import STAGES, fabricate, fabricate_run


def test_export_writes_map_labels_and_report(synthetic_project):
    p = synthetic_project
    fabricate(p, n_mistakes=3)
    res = export.export(p, 0)
    ds = p.pipeline.dataset
    with rasterio.open(res["map"]) as src:
        assert src.count == 2 and src.nodata == 255 and src.crs == ds.crs
        assert src.width == src.height == 64 and src.transform == p.layout.transform
        code, conf = src.read(1), src.read(2)
        assert src.colormap(1)[0][:3] and "class code" in src.descriptions[0]
        assert json.loads(src.tags()["classes"]) == p.pipeline.classes
    assert code.max() < 4 and conf.max() <= 100
    gj = json.loads(open(res["labels"]).read())
    assert len(gj["features"]) == 20
    f = gj["features"][0]
    lon, lat = f["geometry"]["coordinates"]
    assert -180 <= lon <= 180 and -90 <= lat <= 90
    assert f["properties"]["class"] in p.pipeline.classes and f["properties"]["job"] == "j0_00"
    assert f["properties"]["dropped"] is False
    report = open(res["report"]).read()
    assert "| iteration |" in report and export.CHANGE_NOTE in report and "map.tif" in report
    assert "judge" not in report.lower() and "tokens:" in report
    assert res["iteration"] == 0 and (p.root.parent.parent / "out").exists()
    mc = np.load(p.it_dir(0) / "map_class.npy")
    assert (code.reshape(-1) == mc).all()


def test_the_map_covers_the_mapped_windows_and_full_covers_the_layout(tmp_path, monkeypatch):
    big = make_world(tmp_path / "big" / "world.tif", size=640)  # 640 x 640 map pixels: 9 windows
    cfg = make_project_dir(tmp_path / "dira", big, unit_m=2.5)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    lay = p.layout
    monkeypatch.setattr(p.pipeline.encoder, "windows", lambda t, rng: lay.windows()[:1])
    places = lay.places([0, 300, 600 * lay.width])
    labels = {"lon": places[:, 0], "lat": places[:, 1], "label": [0, 1, 2]}
    p.write_labels(pd.DataFrame(labels | {"confidence": "high", "iteration": 0, "dropped": False}))
    train(p)
    with rasterio.open(export.export(p, 0)["map"]) as src:
        code = src.read(1)
        assert src.shape == (640, 640) and src.transform == lay.transform
    assert (
        (code[:256, :256] < 4).all() and (code[256:] == 255).all() and (code[:, 256:] == 255).all()
    )
    with rasterio.open(export.export(p, 0, full=True)["map"]) as src:
        assert (src.read(1) < 4).all() and src.tags()["full"] == "True"


def test_diagnostics_page(synthetic_project):
    p = synthetic_project
    fabricate(p, n_mistakes=3)
    fabricate_run(p)
    res = export.export(p, 0)
    html = Path(res["html"]).read_text()
    assert Path(res["html"]).name == "diagnostics.html" and "__DATA__" not in html
    assert "diagnostics.html" in Path(res["report"]).read_text()
    m = re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S)
    assert m
    d = json.loads(m.group(1))
    assert d["depth"] == 3 and len(d["colors"]) == 4
    assert len(d["corners"]) == 4 and all(-180 <= lon <= 180 for lon, _ in d["corners"])
    job = d["jobs"]["j0_00"]
    assert job["iteration"] == 0 and job["answer"]["label"] == "forest"
    assert [s["name"] for s in job["steps"]] == ["read_memory", "pin", "read"]
    assert all(s["t"] and s["ms"] is not None for s in job["steps"])
    ev = {}
    for e in d["events"]:
        ev.setdefault(e["id"], []).append(e)
    first = next(r["id"] for r in d["records"] if r["creator"] == "LeastSure")
    ops = {e["op"]: e for e in ev[first]}
    assert 0 < ops["add"]["fx"] < 1 and 0 < ops["add"]["fy"] < 1
    assert ops["claim"]["job"] == "j0_00" and ops["done"]["text"].startswith("label:")
    region = next(r["id"] for r in d["records"] if r["creator"] == "Asker")
    assert ev[region][0]["it"] == 1 and ev[region][0]["kind"] == "label"
    spans = d["profile"]["spans"]
    assert {s["name"] for s in spans if s["lane"] == "head"} == {n for n, _, _ in STAGES}
    lane = [s for s in spans if s["lane"] == "0/j0_00"]
    assert {s["cat"] for s in lane} == {"boot", "tool", "model", "exit", "job"}
    names = [s["name"] for s in lane if s["cat"] == "tool"]
    assert names == ["read_memory", "pin", "read"]
    boot = next(s for s in lane if s["cat"] == "boot")
    assert boot["t1"] - boot["t0"] == 3.0 and boot["stage"] == "label"
    assert [s["cat"] for s in spans if s["lane"] == "0/a0_00"] == ["job"]
    assert d["jobs"]["j0_00"]["calls"] == 3 and d["jobs"]["a0_00"]["stage"] == "ask"


def test_diagnostics_holds_the_jobs_of_the_latest_iterations(synthetic_project, monkeypatch):
    import shutil

    from dira import diagnostics

    p = synthetic_project
    fabricate(p, n_mistakes=3)
    fabricate_run(p)
    src = p.it_dir(0) / "runs" / "label" / "j0_00"
    for t in (1, 2):
        shutil.copytree(src, p.it_dir(t) / "runs" / "label" / f"j{t}_00")
    monkeypatch.setattr(diagnostics, "JOB_ITERS", 2)
    d = diagnostics.collect(p, 2)
    assert d["jobs_from"] == 1 and {"j1_00", "j2_00"} <= set(d["jobs"])
    assert not {"j0_00", "a0_00"} & set(d["jobs"])
    assert not [s for s in d["profile"]["spans"] if s["lane"].startswith("0/")]
