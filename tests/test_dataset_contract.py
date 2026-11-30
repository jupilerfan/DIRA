# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import functools
import inspect
import re
from typing import Any

import numpy as np
import pytest

from dira import check, loop, read
from dira.core import Pipeline
from dira.dataset import Dataset, box_at, has_data, select
from dira.run import Run, load_pipeline
from dira.samplers import Pick
from tests.fixtures import is_red, labeler_read, png_array, rasters
from tests.fixtures.parts import PIPELINE, Forest, LeastSure, UnitMeans, World, region_of
from tests.fixtures.world import CLASSES, COLORS


@pytest.fixture(scope="module", params=["demo", "multiband", "stack"])
def pipeline(request, world, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    if request.param == "demo":
        ds, pixel_m = World(world), 10.0
    elif request.param == "stack":
        ds, pixel_m = World(rasters.stack(root / "st.tif")), None
    else:
        ds, pixel_m = World(rasters.multiband(root / "mb.tif")), 10.0
    encoder = UnitMeans(ds, pixel_m)
    return Pipeline(
        "t", CLASSES, [ds], encoder, Forest(4), [LeastSure()], COLORS, region=region_of(ds)
    )


def _site(ds: Any) -> tuple[float, float]:
    from rasterio.warp import transform

    west, south, east, north = ds.bounds
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [(west + east) / 2], [(south + north) / 2])
    return float(lon), float(lat)


def _other(ds: Any, unit_m: float) -> tuple[float, float]:
    from rasterio.warp import transform

    _, south, east, _ = ds.bounds
    u = 2 * unit_m
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [east - u], [south + u])
    return float(lon), float(lat)


def _steps(ds: Dataset) -> int:
    return len(ds.dates()) or 1


def _tool(pipeline, datasets=None, buffer=None):
    pick = Pick(*_site(pipeline.dataset), buffer or 4 * pipeline.unit_m)
    return read.tool(read.JobView(pipeline, pick, []), datasets or pipeline.datasets)


CENTER = (read.OUT_PX // 2, read.OUT_PX // 2)


def _pick_at(caption: str) -> tuple[float, float]:
    found = re.search(r"Your pick \(red square\) is at x (-?\d+), y (-?\d+)\.", caption)
    assert found, caption
    return float(found[1]), float(found[2])


def test_declaration(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    assert isinstance(ds, Dataset) and ds.description and ds.bands and not hasattr(ds, "unit_m")
    assert len(ds.color) in (0, 1, 3) and set(ds.color) <= set(ds.bands)
    ll = _site(ds)
    doc = _tool(pipeline).__doc__ or ""
    assert "truth" not in doc.lower() and all(b in doc for b in ds.bands)
    wide = ds.bounds[2] - ds.bounds[0]
    crs = pipeline.region.crs
    first = ds.dates()[:1] or None
    arr, labels = ds.read(box_at(crs, *ll, wide), None, first, width=32, height=32)
    assert arr.shape == (1, len(ds.bands), 32, 32) and labels == (first or [""])
    arr, labels = ds.read(box_at(crs, *ll, 7 * u), [list(ds.bands)[-1]])
    assert arr.shape[:2] == (_steps(ds), 1) and labels == (ds.dates() or [""])
    assert has_data(ds, *ll, u, crs) and not has_data(ds, ll[0], ll[1] + 1, u, crs)


def test_read_shapes(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    for w in (u, 7 * u, 40 * u):
        arr, labels = ds.read(box_at(pipeline.region.crs, *_site(ds), w))
        assert arr.dtype == np.float32 and arr.shape[:2] == (_steps(ds), len(ds.bands))
        assert labels == (ds.dates() or [""])
        assert arr.shape[2] == arr.shape[3] > 0


def test_the_first_view_outlines_the_pick_at_its_center_and_zoom_moves_it(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    tool = _tool(pipeline)
    ll = _site(ds)
    one = {"period": ds.dates()[:1]} if ds.dates() else {}
    out = tool(**one)
    assert len(out) == 2 and _pick_at(out[0]) == CENTER
    assert f"{8 * u:.4g} x {8 * u:.4g} m" in out[0]
    arr = png_array(out[1].data)[-read.OUT_PX :]
    assert arr.shape == (read.OUT_PX, read.OUT_PX, 3)
    mid = (read.OUT_PX - 1) / 2
    ys, xs = np.nonzero(is_red(arr))
    assert len(ys) > 40
    assert abs((ys.min() + ys.max()) / 2 - mid) <= 1.5
    assert abs((xs.min() + xs.max()) / 2 - mid) <= 1.5
    assert ys.max() - ys.min() >= 8
    zoomed = tool(zoom=[read.OUT_PX // 2, read.OUT_PX // 2, read.OUT_PX, read.OUT_PX])[0]
    assert _pick_at(zoomed) == (0, 0) and f"{4 * u:.4g} x {4 * u:.4g} m" in zoomed
    assert tool(x=0, y=0) == tool(lon=ll[0], lat=ll[1])
    for b in (2 * u, 50 * u, 1000 * u):
        cap = tool(lon=ll[0], lat=ll[1], buffer=b, **one)[0]
        assert f"{2 * b:.4g} x {2 * b:.4g} m" in cap and _pick_at(cap) == CENTER
    params = {"dataset", "lon", "lat", "buffer", "view", "zoom", "x", "y", "bands"}
    params |= {"expression", "overlay"} | ({"period", "stat"} if ds.dates() else set())
    assert set(inspect.signature(tool).parameters) == params


def test_read_images_and_tables(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    tool = _tool(pipeline)
    read_ = functools.partial(tool, lon=_site(ds)[0], lat=_site(ds)[1])
    names = list(ds.bands)
    b = 4 * u
    gray = read_(bands=[names[-1]], buffer=b)
    assert len(gray) == 2 and f"gray = {names[-1]}" in gray[0]
    rgb = read_(bands=names[-3:], buffer=b)
    assert len(rgb) == 2 and ("RGB =" in rgb[0] or "true color" in rgb[0])
    lines = read_().splitlines()
    n = 2 + _steps(ds)
    assert len(lines) == n and "n_px" in lines[1] and all(b in lines[1] for b in names)
    one = read_(expression=f"{names[0]} * 2").splitlines()
    assert len(one) == n and f"{names[0]} * 2" in one[1]
    with pytest.raises(ValueError):
        read_(period=["1999-01-01"] if ds.dates() else ["2024-06-01"])
    bad: list[dict] = [
        {"bands": ["nope"]},
        {"expression": "__import__('os')"},
        {"bands": [names[0], names[0]], "buffer": b},
        {"buffer": 0},
        {"dataset": "csv"},
        {"stat": "argmax"},
    ]
    if ds.dates():
        assert lines[3].split()[0] == "2024-06-15"
        mean = read_(stat="mean").splitlines()
        assert len(mean) == 1 + len(names) and mean[1].startswith("mean of b0 = ")
        assert mean[1].endswith("(3 valid)")
        peak = read_(stat="peak", expression="b1 - b0", period=["2024-06-10/2024-07-31"])
        assert peak.splitlines()[1].startswith("peak of b1 - b0 = 2024-")
        assert "· 2024-06-01, 2024-06-15, 2024-07-01 ·" in read_(buffer=b)[0]
        both = read_(buffer=b, period=["2024-06-01", "2024-06-15"])[0]
        assert "· 2024-06-01, 2024-06-15 ·" in both and "in any panel" in both
        assert "· 2024-06-01, 2024-06-15 ·" in tool()[0]
        doc = tool.__doc__ or ""
        assert "Dates: 2024-06-01, 2024-06-15, 2024-07-01." in doc
        assert "An image shows one panel for each date" in doc
        bad += [{"period": p} for p in (["2025-01-01"], [2], ["June"])]
    for args in bad:
        with pytest.raises(ValueError):
            read_(**args)


def test_reads_elsewhere_give_the_same_table_and_move_only_the_view(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    lon, lat = _other(ds, u)
    tool = _tool(pipeline)
    plain = read.tool(read.JobView(pipeline, None, []), pipeline.datasets)
    assert tool(lon=lon, lat=lat) == plain(lon=lon, lat=lat)
    assert _pick_at(tool()[0]) == CENTER
    cap = tool(lon=lon, lat=lat, buffer=4 * u)[0]
    x, y = _pick_at(cap)
    assert x < 0 and y < 0
    assert _pick_at(tool()[0]) == (x, y)
    with pytest.raises(ValueError, match="no view yet"):
        plain()
    with pytest.raises(ValueError, match="no .* data at"):
        tool(lon=lon, lat=lat + 1)
    with pytest.raises(ValueError, match="give both lon and lat"):
        tool(lon=lon)
    with pytest.raises(ValueError, match="give both x and y"):
        tool(x=50)


def test_numeric_means_precede_expressions_and_date_reductions():
    class Samples(Dataset):
        description = "Two dates with different native samples."
        bands = {"red": "red", "nir": "near infrared"}
        labels = ["2024-06-01", "2024-07-01"]

        def dates(self):
            return self.labels

        def read(self, box, bands=None, dates=None, *, width=None, height=None):
            self.request = box, width, height
            arr = np.array([[[[1, 9]], [[3, 11]]], [[[2, np.nan]], [[6, 10]]]], np.float32)
            if width is not None and height is not None:
                arr = np.repeat(arr, width // 2, -1).repeat(height, -2)
            steps = select(self.labels, dates)
            picks = [list(self.bands).index(b) for b in bands or self.bands]
            return arr[steps][:, picks], [self.labels[t] for t in steps]

    ds = Samples()
    crs, ll = "EPSG:5070", (-94.23, 41.575)
    region = box_at(crs, *ll, 1000)
    pipeline = Pipeline("t", CLASSES, [ds], samplers=[LeastSure()], unit_m=20, region=region)
    tool = read.tool(read.JobView(pipeline, None, []), [ds])
    expression = "(nir-red)/(nir+red)"
    table = tool(lon=ll[0], lat=ll[1], expression=expression).splitlines()
    assert table[2].split() == ["2024-06-01", "0.167", "2"]
    assert table[3].split() == ["2024-07-01", "0.600", "1"]
    box, width, height = ds.request
    assert box == box_at(crs, *ll, 20) and width is height is None
    assert " = 0.383 (2 valid)" in tool(lon=ll[0], lat=ll[1], expression=expression, stat="mean")
    tool(lon=ll[0], lat=ll[1], expression=expression, buffer=50, period=["2024-06-01"])
    assert ds.request == (box_at(crs, *ll, 100), read.OUT_PX, read.OUT_PX)


MINIMAL = """

import numpy as np

from dira import Encoder, Layout, Pipeline
from tests.fixtures import documented_dataset
from tests.fixtures.world import CLASSES, COLORS
from tests.fixtures.parts import Forest, LeastSure, region_of

Noise = documented_dataset()
Basemap = type("Basemap", (Noise,), {"name": "basemap", "color": ("g",)})


class Means(Encoder):
    def __init__(self, ds):
        self.layout = Layout.over(ds.crs, ds.bounds, 10.0)

    def encode(self, r, c, h, w):
        return np.zeros((h * w, 1), np.float32)


def build(cfg):
    ds = Noise()
    return Pipeline(
        "t", CLASSES, [ds, Basemap()], Means(ds), Forest(len(CLASSES)), [LeastSure()], COLORS,
        region=region_of(ds),
    )
"""


def test_minimal_custom_dataset_passes_check(project_dir):
    project_dir.pipeline_path.write_text(PIPELINE + MINIMAL)
    out = check.check(project_dir)
    assert out["ok"], out["errors"]
    assert out["dataset"]["region_m"] == 640.0 and out["encoder"]["layout"] == [64, 64]
    pipeline = load_pipeline(project_dir)
    assert [d.name for d in pipeline.datasets] == ["noise", "basemap"]
    loop.create(project_dir.run_root, project_dir)
    lon, lat = _site(pipeline.dataset)
    read_ = labeler_read(Run(project_dir.run_root))
    img = read_(lon=lon, lat=lat, dataset="basemap", buffer=4 * pipeline.unit_m)
    assert len(img) == 2 and img[0].startswith("basemap · gray = g · ")
    assert len(read_(lon=lon, lat=lat).splitlines()) == 3


def test_every_dataset_is_described_and_a_later_time_stack_reads_by_date(world, tmp_path):
    ds = World(world)
    kind = type("Stack", (World,), {"name": "stack"})
    stack = kind(rasters.stack(tmp_path / "st.tif"))
    stack.bands = {k: f"band {k[1:]} reflectance" for k in stack.bands}
    pipeline = Pipeline("t", CLASSES, [ds, stack], samplers=[LeastSure()], unit_m=10.0,
                        region=region_of(ds))  # fmt: skip
    tool = _tool(pipeline)
    doc = tool.__doc__ or ""
    first, second = (x for x in doc.splitlines() if x.startswith('- "'))
    assert first.startswith(f'- "{ds.name}" (default): ') and "One image, no dates." in first
    assert second.startswith('- "stack": ') and "b0 band 0 reflectance" in second
    assert "Dates: 2024-06-01, 2024-06-15, 2024-07-01." in second
    assert "the mean over the 10 m square there" in doc and "period: dates" in doc
    assert {"period", "stat"} <= set(inspect.signature(tool).parameters)
    lon, lat = _site(ds)
    assert len(tool(lon=lon, lat=lat, dataset="stack", period=["2024-06-15"]).splitlines()) == 3
    peak = tool(lon=lon, lat=lat, dataset="stack", expression="b0", stat="peak")
    assert peak.splitlines()[1].startswith("peak of b0 = 2024-")
    for bad in ({"period": ["2024-06-15"]}, {"stat": "mean"}):
        with pytest.raises(ValueError, match="has no dates"):
            tool(lon=lon, lat=lat, **bad)
