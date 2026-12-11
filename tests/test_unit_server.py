# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import asyncio
import json
import re

import numpy as np
import pytest
from rasterio.transform import from_bounds
from shapely.geometry import Point
from shapely.ops import transform

from dira import labels as lab
from dira import read, render
from dira.agents.runner import read_jsonl
from dira.dataset import Dataset, select
from dira.job import Job
from dira.layout import Box, transformer
from dira.samplers import Pick
from tests.fixtures import call, center_pick, is_red, job_dir, png_array, serve
from tests.fixtures.synthetic_run import label_rows, make_run

CRS = "EPSG:32615"
WIDE = Box(CRS, (440000.0, 4650000.0, 442000.0, 4651000.0))


class Ground(Dataset):
    description = "coordinates times the number of the date"
    bands = {"x": "easting", "y": "northing"}

    def __init__(self, labels=("2025-01-01", "2025-02-01", "2025-03-01")):
        self.labels = list(labels)
        self.requests = []

    def dates(self):
        return self.labels

    def read(self, box, bands=None, dates=None, *, width=None, height=None):
        steps = select(self.labels, dates)
        self.requests.append((box, bands, dates, width, height))
        width, height = width or 1, height or 1
        rows, cols = np.indices((height, width))
        west, south, east, north = box.bounds
        xs, ys = from_bounds(west, south, east, north, width, height) * (cols + 0.5, rows + 0.5)
        planes = {"x": xs, "y": ys}
        out = np.stack([planes[b] for b in bands or self.bands]).astype(np.float32)
        return np.stack([out * (t + 1) for t in steps]), [self.labels[t] for t in steps]

    def last(self):
        box, *rest = self.requests[-1]
        return pytest.approx(box.bounds, abs=0.01), *rest


def _ll(gx, gy):
    return transformer(CRS, "EPSG:4326").transform(gx, gy)


def _text(res) -> str:
    return "\n".join(c.text for c in res.content if c.type == "text")


def _images(res) -> list[np.ndarray]:
    import base64

    return [png_array(base64.b64decode(c.data)) for c in res.content if c.type == "image"]


def _session(run, pick=None, job="j0_00"):
    directory = job_dir(run, pick, job)
    env = serve(run, directory)

    def use(name, **args):
        async def fn(s):
            return await s.call_tool(name, args)

        return call(env, fn)

    return use, env, directory


def _ground_bounds(geom):
    return transform(transformer("EPSG:4326", CRS).transform, geom).bounds


def test_a_job_reads_its_pick_and_draws_labels_into_its_own_file(synthetic_run):
    p = synthetic_run
    pick = center_pick(p)
    lab.save(p.root / lab.FILE, label_rows([(pick.lon, pick.lat)], [1], p.pipeline.classes))
    use, env, d = _session(p, pick)

    async def listed(s):
        return (await s.list_tools()).tools

    tools = {t.name: t for t in call(env, listed)}
    assert list(tools) == ["read", "draw"]
    params = set(tools["read"].input_schema["properties"])
    assert {"lon", "lat", "buffer", "view", "zoom", "x", "y", "overlay"} <= params
    assert not {"period", "stat"} & params and "Image budget" not in str(tools["read"].description)
    assert set(tools["draw"].input_schema["properties"]) == {"labels"}

    first = use("read")
    cap = _text(first)
    assert cap.startswith("image · true color · 448 x 448 px · 200 x 200 m")
    assert "Your pick (red square) is at x 224, y 224." in cap and "Images left" not in cap
    (img,) = _images(first)
    ys, xs = is_red(img).nonzero()
    assert img.shape == (448, 448, 3) and abs(xs.mean() - 224) < 3 and abs(ys.mean() - 224) < 3
    spot = _text(use("read", x=224, y=224))
    assert (
        spot.split("\n", 1)[1] == _text(use("read", lon=pick.lon, lat=pick.lat)).split("\n", 1)[1]
    )
    assert "n_px" in spot

    items = [
        {"shape": [224, 224], "label": "Water", "attributes": {"depth": 2}},
        {"note": "shadows here are still forest"},
        {"shape": [[45, 45], [134, 45], [134, 134]], "label": "forest", "note": "a stand"},
    ]
    assert _text(use("draw", labels=items)) == "saved j0_00/d1, j0_00/d2, j0_00/d3"
    for bad, why in (
        ([{"shape": [224, 224], "label": "unknown"}], "'unknown' is no class"),
        ([{"shape": [224, 224]}], "give a label, a note or both"),
        ([{"label": "water", "note": "all of it"}], "a label needs a shape"),
        ([{"shape": [500, 40], "label": "water"}], "outside your view: x 0 to 448"),
        ([{"shape": [[1, 1], [2, 2]], "label": "water"}], "3 corners or more"),
        ([{"shape": [180, 180], "label": "water"}, {"label": "water", "color": "red"}], "the keys"),
    ):
        res = use("draw", labels=bad)
        assert res.is_error and why in _text(res) and "Nothing was saved" in _text(res)
    mine = lab.load(d / lab.FILE)
    assert list(mine["id"]) == ["j0_00/d1", "j0_00/d2", "j0_00/d3"]
    assert list(mine["label"]) == ["water", None, "forest"] and set(mine["iteration"]) == {0}
    assert mine["geometry"][0].equals_exact(Point(pick.lon, pick.lat), 1e-7)
    assert mine["geometry"][1].geom_type == "Polygon" and json.loads(mine["attributes"][0]) == {
        "depth": 2
    }
    assert len(lab.load(p.root / lab.FILE)) == 1

    shown = _text(use("read", dataset="labels"))
    assert shown.startswith("labels: 4 in your view")
    assert "j0_00/d1 · water · point at x 224, y 224" in shown
    assert 'j0_00/d2 · note · polygon at x 224, y 224 "shadows here are still forest"' in shown
    assert "j0_00/d3 · forest · polygon at x 104, y 75" in shown
    over = use("read", overlay=["labels"])
    assert "labels in view: forest 2, water 1, note 1" in _text(over)
    assert (_images(over)[0] != img).any()

    other = Pick(pick.lon, pick.lat, 50)
    use2, _, d2 = _session(p, other, "j0_01")
    assert "100 x 100 m" in _text(use2("read"))
    assert _text(use2("read", dataset="labels")).startswith("labels: 1 in your view")
    assert _text(use2("draw", labels=[{"shape": [224, 224], "label": "field"}])) == "saved j0_01/d1"
    assert list(lab.load(d2 / lab.FILE)["id"]) == ["j0_01/d1"] and len(lab.load(d / lab.FILE)) == 3

    log = read_jsonl(d / "tools.jsonl")
    assert [r["tool"] for r in log] == ["read"] * 3 + ["draw"] * 7 + ["read"] * 2
    assert [r["ok"] for r in log if r["tool"] == "draw"] == [True] + [False] * 6
    assert [r["n_images"] for r in log] == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    url, _ = env
    unbound = call((url, "nobody"), lambda s: s.call_tool("read", {}))
    assert unbound.is_error and "bound to no job" in _text(unbound)


def test_the_view_follows_each_read_and_draw_places_shapes_in_it(synthetic_run):
    primary, other = Ground(), Ground(["2024-01-01", "2024-02-01"])
    other.name, other.color = "other", ("x", "y", "x")
    p = synthetic_run
    p.pipeline.region, p.pipeline.datasets, p.pipeline.unit_m = WIDE, [primary, other], 10
    lon, lat = _ll(441000, 4650500)
    use, env, d = _session(p, Pick(lon, lat, 200))

    def ok(**args):
        res = use("read", **args)
        assert not res.is_error, _text(res)
        return _text(res)

    first = use("read")
    assert "gray = x · 2025-01-01, 2025-02-01, 2025-03-01" in _text(first)
    assert primary.last() == ((440800, 4650300, 441200, 4650700), ["x"], None, 448, 448)
    top = render.HEADER_PX
    panels = [_images(first)[0][y : y + 448, x : x + 448, 1] for x, y in ((0, top), (456, top))]
    panels.append(_images(first)[0][2 * top + 456 :, :448, 1])
    dark, middle, bright = (np.median(p) for p in panels)
    assert dark < 5 and 50 < middle < 200 and bright > 250
    ok(zoom=[112, 112, 336, 336])
    assert primary.last()[0] == (440900, 4650400, 441100, 4650600)
    assert "Your pick (red square) is at x 0, y 224." in ok(zoom=[224, 0, 672, 448])
    assert primary.last()[0] == (441000, 4650400, 441200, 4650600)
    one = use("read", bands=["y"], period=["2025-02-01"])
    assert "gray = y · 2025-02-01 ·" in _text(one)
    assert primary.last()[1:3] == (["y"], ["2025-02-01"])
    img = _images(one)[0][top:, :, 1]
    assert img.shape == (448, 448) and img[:20].mean() > 240 and img[-20:].mean() < 15
    ok(lon=lon, lat=lat, buffer=400)
    assert primary.last() == ((440600, 4650100, 441400, 4650900), ["y"], ["2025-02-01"], 448, 448)
    assert "gray = x - y · 2025-02-01" in ok(expression="x - y")
    assert ok(dataset="other").startswith("other · true color · 2024-01-01, 2024-02-01 ·")
    assert other.last() == ((440600, 4650100, 441400, 4650900), ["x", "y"], None, 448, 448)
    assert "2024-02-01" in ok(x=112, y=336)
    assert other.last() == ((440795, 4650295, 440805, 4650305), ["x", "y"], None, None, None)
    assert "2025-03-01" in ok(x=112, y=336, dataset="ground")
    assert primary.last()[2] is None
    deg = transformer(CRS, "EPSG:4326").transform_bounds(441000, 4650500, 441100, 4650600)
    ok(view=list(deg))
    assert other.requests[-1][0].bounds == pytest.approx((441000, 4650500, 441100, 4650600), abs=1)

    n = len(primary.requests) + len(other.requests)
    for args, message in (
        ({"zoom": [50, 50, 10, 10]}, "zoom is [left, top, right, bottom]"),
        ({"x": 50}, "give both x and y"),
        ({"overlay": ["map"]}, 'overlay takes ["labels"]'),
        ({"stat": "mean"}, "stat collapses a table"),
        ({"dataset": "nope"}, "dataset must be one of ['ground', 'other', 'labels']"),
        ({"lon": lon, "lat": lat, "buffer": 0}, "buffer must be more than 0 m"),
        ({"period": ["1999-01-01"]}, "no image on 1999-01-01"),
        ({"bands": ["missing"]}, "unknown name 'missing'"),
        ({"lon": lon, "lat": lat, "buffer": 400, "bands": ["missing"]}, "unknown name 'missing'"),
        ({"zoom": [0, 0, 50, 50], "period": ["1999-01-01"]}, "no image on 1999-01-01"),
        ({"bands": ["x", "y"]}, "one name (gray) or three (RGB)"),
        ({"view": [1, 2, 3]}, "view is [west, south, east, north] in degrees"),
        (
            {"dataset": "labels", "view": [lon, lat, lon + 0.01, lat + 0.01], "zoom": [5, 5, 1, 1]},
            "zoom is [left, top",
        ),
    ):
        res = use("read", **args)
        assert res.is_error and message in _text(res), args
    assert len(primary.requests) + len(other.requests) == n
    ok()
    assert other.requests[-1][0].bounds == pytest.approx((441000, 4650500, 441100, 4650600), abs=1)

    ok(lon=lon, lat=lat, buffer=100)
    drawn = [
        {"shape": [336, 112], "label": "water"},
        {"shape": [[0, 0], [224, 0], [224, 224], [0, 224]], "label": "forest"},
        {"note": "the whole view"},
    ]
    assert _text(use("draw", labels=drawn)) == "saved j0_00/d1, j0_00/d2, j0_00/d3"
    point, square, note = lab.load(d / lab.FILE)["geometry"]
    assert _ground_bounds(point)[:2] == pytest.approx((441050, 4650550), abs=0.01)
    assert _ground_bounds(square) == pytest.approx((440900, 4650500, 441000, 4650600), abs=0.01)
    assert _ground_bounds(note) == pytest.approx((440900, 4650400, 441100, 4650600), abs=0.5)


def test_an_image_budget_counts_images_only_and_holds_under_concurrent_reads(synthetic_run):
    p = synthetic_run
    p.settings["image_budget"] = 3
    use, env, d = _session(p)
    assert "Images left: 2." in _text(use("read"))
    for args in ({"x": 224, "y": 224}, {"dataset": "labels"}):
        assert "Images left" not in _text(use("read", **args))
    assert not use("draw", labels=[{"shape": [224, 224], "label": "water"}]).is_error
    assert "Images left: 1." in _text(use("read", zoom=[112, 112, 336, 336]))

    async def race(s):
        return await asyncio.gather(*(s.call_tool("read", {}) for _ in range(2)))

    async def draws(s):
        item = {"shape": [224, 224], "label": "water"}
        return await asyncio.gather(*(s.call_tool("draw", {"labels": [item]}) for _ in range(4)))

    assert not any(r.is_error for r in call(env, draws))
    assert list(lab.load(d / lab.FILE)["id"]) == [f"j0_00/d{i}" for i in range(1, 6)]

    replies = [_text(r) for r in call(env, race)]
    assert sum("Images left: 0." in r for r in replies) == 1
    assert sum("Image budget used up" in r for r in replies) == 1
    over = use("read", overlay=["labels"])
    assert over.is_error and "Image budget used up" in _text(over)
    assert "n_px" in _text(use("read", x=224, y=224))
    log = read_jsonl(d / "tools.jsonl")
    assert sum(r["n_images"] for r in log) == 3
    assert [r["ok"] for r in log if r["tool"] == "read"].count(False) == 2


def test_image_px_sizes_every_view_and_maps_draws_through_it(tmp_path, world):
    for bad in (32, 4096, "1000"):
        with pytest.raises(ValueError, match="image_px must be an integer from 64 to 2048"):
            make_run(tmp_path / str(bad), world, labeler={"image_px": bad})
    p = make_run(tmp_path, world, labeler={"image_px": 1000})
    pick = center_pick(p)
    use, env, d = _session(p, pick)

    async def listed(s):
        return {t.name: t for t in (await s.list_tools()).tools}

    doc = call(env, listed)["read"].description
    assert "an image (1000 px)" in doc and "[250, 250, 750, 750] zooms in" in doc

    first = use("read")
    assert _text(first).startswith("image · true color · 1000 x 1000 px · 200 x 200 m")
    assert "Your pick (red square) is at x 500, y 500." in _text(first)
    (img,) = _images(first)
    ys, xs = is_red(img).nonzero()
    assert img.shape == (1000, 1000, 3) and abs(xs.mean() - 500) < 3 and abs(ys.mean() - 500) < 3

    zoomed = _text(use("read", zoom=[250, 250, 750, 750]))
    assert zoomed.startswith("image · true color · 1000 x 1000 px · 100 x 100 m")
    assert "Your pick (red square) is at x 500, y 500." in zoomed
    res = use("draw", labels=[{"shape": [1500, 40], "label": "water"}])
    assert res.is_error and "outside your view: x 0 to 1000" in _text(res)
    assert not use("draw", labels=[{"shape": [500, 500], "label": "water"}]).is_error
    (drawn,) = lab.load(d / lab.FILE)["geometry"]
    assert drawn.equals_exact(Point(pick.lon, pick.lat), 1e-7)


@pytest.mark.parametrize(
    "region_epsg, primary_epsg, rotation",
    [(5070, 5070, 0), (3857, 3857, 0), (5070, 5070, 30), (32615, 3857, 0)],
)
def test_projected_imagery_lands_where_the_labeler_draws(
    synthetic_run, tmp_path, region_epsg, primary_epsg, rotation
):
    import rasterio
    from parts import raster
    from rasterio import Affine
    from rasterio.enums import Resampling
    from rasterio.warp import transform as warp
    from rasterio.warp import transform_bounds

    from tests.fixtures.rasters import write

    region = Box(
        f"EPSG:{region_epsg}",
        transform_bounds("EPSG:4326", f"EPSG:{region_epsg}", -94.26, 41.55, -94.20, 41.60),
    )
    lon, lat = -94.23, 41.575
    res, side = 50.0, 400
    rows, cols = np.indices((side, side), dtype=np.float32)
    datasets = []
    for epsg in dict.fromkeys([primary_epsg, 5070]):
        (x0,), (y0,) = warp("EPSG:4326", f"EPSG:{epsg}", [lon], [lat])
        image = write(
            tmp_path / f"projected-{epsg}.tif",
            np.stack([cols + 1, rows + 1]),
            epsg=epsg,
            origin=(x0 - 10000, y0 + 10000),
            res=res,
            tiled=True,
            descriptions=("col", "row"),
        )
        with rasterio.open(image, "r+") as src:
            if rotation:
                src.transform = (
                    Affine.translation(x0, y0)
                    * Affine.rotation(rotation)
                    * Affine.scale(res, -res)
                    * Affine.translation(-side / 2, -side / 2)
                )
            src.build_overviews([2], Resampling.nearest)
        datasets.append(raster.RasterDataset(image, cache_dir=tmp_path))
    data = datasets[-1]
    datasets[0].name = "primary" if len(datasets) > 1 else data.name
    pipeline = synthetic_run.pipeline
    pipeline.region, pipeline.datasets, pipeline.unit_m = region, datasets, 20
    job = Job(pipeline, Pick(lon, lat, 3000), "j0_00", own=tmp_path / lab.FILE)
    tool = read.tool(job, datasets)
    tool()
    tool(zoom=[224, 0, 448, 224], dataset=data.name, bands=["col"])
    w, h = job.current().size()
    arr, labels = read.pixels(data, job.current().box, None, ["col", "row"], w, h)
    assert labels == [""]
    with rasterio.open(data.path) as src:
        to_source = ~src.transform
    for row, col in ((100, 120), (300, 330)):
        x, y = col + 0.5, row + 0.5
        lab.draw_tool(job)(labels=[{"shape": [x, y], "label": "water"}])
        drawn = lab.load(tmp_path / lab.FILE)["geometry"].iloc[-1]
        (sx,), (sy,) = warp("EPSG:4326", data.crs, [drawn.x], [drawn.y])
        source_col, source_row = to_source * (sx, sy)
        assert np.allclose(arr[0, :, row, col], [source_col + 0.5, source_row + 0.5], atol=1.1)
        spot = re.search(r"at lon (\S+), lat (\S+)", tool(x=x, y=y))
        assert spot and (float(spot[1]), float(spot[2])) == pytest.approx(
            (drawn.x, drawn.y), abs=1e-6
        )
    for ds in datasets:
        ds.close()
