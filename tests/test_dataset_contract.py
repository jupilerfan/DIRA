# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A Dataset that keeps the contract gets the `read` tool and the panels, whatever the input
raster looks like: the synthetic world, an awkward multiband image, or a time stack."""

import inspect
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from rasterio import Affine

from dira import Layout, check, chips, read
from dira.core import Encoder, Pipeline
from dira.dataset import Dataset, has_data
from dira.mcp_server import CONTRACTS
from tests.fixtures import at_site, is_red, png_array, rasters
from tests.fixtures.parts import CLASSES, COLORS, Forest, LeastSure, UnitMeans, World


@pytest.fixture(scope="module", params=["demo", "multiband", "stack"])
def pipeline(request, world, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    if request.param == "demo":
        ds, pixel_m = World(world, stretch=(0, 255)), 10.0
    elif request.param == "stack":
        ds, pixel_m = World(rasters.stack(root / "st.tif")), None
    else:
        ds, pixel_m = World(rasters.multiband(root / "mb.tif")), 10.0
    encoder = UnitMeans(ds, pixel_m)
    return Pipeline("t", CLASSES, [ds], encoder, Forest(), [LeastSure()], COLORS)


def _site(ds: Dataset) -> tuple[float, float]:
    """The centre of the region's bounds, which holds imagery in every test raster."""
    from rasterio.warp import transform

    assert ds.bounds is not None
    west, south, east, north = ds.bounds
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [(west + east) / 2], [(south + north) / 2])
    return float(lon), float(lat)


def _other(ds: Dataset, unit_m: float) -> tuple[float, float]:
    """A place near the bottom-right corner of the region."""
    from rasterio.warp import transform

    assert ds.bounds is not None
    _, south, east, _ = ds.bounds
    u = 2 * unit_m
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [east - u], [south + u])
    return float(lon), float(lat)


def _steps(ds: Dataset) -> int:
    return len(ds.time_labels) if ds.time_labels else 1


def test_declaration(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    assert isinstance(ds, Dataset) and ds.description and ds.bands and not hasattr(ds, "unit_m")
    assert ds.true_color is None or set(ds.true_color) <= set(ds.bands)
    ll = _site(ds)
    doc = read.tools(pipeline.datasets, u, ll)["read"].__doc__ or ""
    assert "truth" not in doc.lower() and all(b in doc for b in ds.bands)
    wide = ds.bounds[2] - ds.bounds[0]
    assert ds.read(*ll, wide, None, [0], 32).shape == (1, len(ds.bands), 32, 32)
    assert ds.read(*ll, 7 * u, [list(ds.bands)[-1]]).shape[:2] == (_steps(ds), 1)
    assert has_data(ds, *ll, u) and not has_data(ds, ll[0], ll[1] + 1, u)


def test_read_shapes(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    for w in (u, 7 * u, 40 * u):
        arr = ds.read(*_site(ds), w, None)
        assert arr.dtype == np.float32 and arr.shape[:2] == (_steps(ds), len(ds.bands))
        assert arr.shape[2] == arr.shape[3] > 0


def test_read_default_image_is_outlined_at_the_center(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    tool = read.tools(pipeline.datasets, u, _site(ds))["read"]
    read_ = at_site(tool, *_site(ds))
    one = (
        {"period": [ds.time_labels[0]]} if ds.time_labels else {}
    )  # without period every date shows
    out = read_(buffer=4 * u, **one)
    assert len(out) == 2 and isinstance(out[0], str) and "outlined in red" in out[0]
    arr = png_array(out[1].data)
    assert arr.shape == (read.OUT_PX, read.OUT_PX, 3)
    mid = (read.OUT_PX - 1) / 2
    ys, xs = np.nonzero(is_red(arr))
    assert len(ys) > 40
    assert abs((ys.min() + ys.max()) / 2 - mid) <= 1.5
    assert abs((xs.min() + xs.max()) / 2 - mid) <= 1.5
    assert ys.max() - ys.min() >= 8  # a hollow frame the fake labeler can sample inside
    for b in (2 * u, 50 * u, 1000 * u):  # any width, no cap
        assert f"{2 * b:g} m across" in read_(buffer=b, **one)[0]
    params = {"bands", "buffer", "expression", "lon", "lat"}
    params |= {"period", "stat"} if ds.time_labels else set()
    assert set(inspect.signature(tool).parameters) == params


def test_read_images_and_tables(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    read_ = at_site(read.tools(pipeline.datasets, u, _site(ds))["read"], *_site(ds))
    names = list(ds.bands)
    b = 4 * u
    gray = read_(bands=[names[-1]], buffer=b)
    assert len(gray) == 2 and "grayscale" in gray[0]
    rgb = read_(bands=names[-3:], buffer=b)
    assert len(rgb) == 2 and ("RGB =" in rgb[0] or "true color" in rgb[0])
    lines = read_().splitlines()
    n = 1 + _steps(ds)
    assert len(lines) == n and "n_px" in lines[0] and all(b in lines[0] for b in names)
    one = read_(expression=f"{names[0]} * 2").splitlines()
    assert len(one) == n and f"{names[0]} * 2" in one[0]
    with pytest.raises(ValueError):
        read_(period=["2024-06-01"] if ds.time_labels is None else ["1999-01-01"])
    for bad in (
        {"bands": ["nope"]},
        {"expression": "__import__('os')"},
        {"bands": [names[0], names[0]], "buffer": b},
        {"buffer": 0},
        {"dataset": "csv"},
        {"stat": "argmax"},
    ):
        with pytest.raises(ValueError):
            read_(**bad)


def test_at_reads_another_place_like_a_labeler_there(pipeline):
    ds, u = pipeline.dataset, pipeline.unit_m
    lon, lat = _other(ds, u)
    read_ = read.tools(pipeline.datasets, u, _site(ds))["read"]
    there = at_site(read.tools(pipeline.datasets, u, (lon, lat))["read"], lon, lat)
    assert read_(lon=lon, lat=lat) == there()
    cap = read_(lon=lon, lat=lat, buffer=4 * u)[0]
    assert f"at lon {lon:.5f}, lat {lat:.5f}" in cap and "to label" not in cap
    with pytest.raises(ValueError, match="no .* data at"):
        read_(lon=lon, lat=lat + 1)
    with pytest.raises(ValueError, match="give both lon and lat"):
        read_(lon=lon)
    with pytest.raises(ValueError, match="give a place, lon and lat"):
        read_()
    assert read.tools(pipeline.datasets, u)["read"](lon=lon, lat=lat) == read_(lon=lon, lat=lat)


def test_dataset_reads_never_overlap(pipeline, monkeypatch):
    """The model may issue two `read` calls in one turn; GDAL handles are not thread-safe."""
    ds = pipeline.dataset
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()
    original = type(ds).read

    def slow(self, lon, lat, width_m, bands=None, time_indices=None, px=None):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.02)
        out = original(self, lon, lat, width_m, bands, time_indices, px)
        with lock:
            state["active"] -= 1
        return out

    monkeypatch.setattr(type(ds), "read", slow)
    tool = at_site(read.tools(pipeline.datasets, pipeline.unit_m, _site(ds))["read"], *_site(ds))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda i: tool(buffer=8.0 + i), range(8)))
    assert state["peak"] == 1


def test_sheet_grid_is_near_square():
    tile = np.zeros((8, 8, 3), dtype=np.uint8)
    for n, (cols, rows) in {
        1: (1, 1),
        2: (2, 1),
        3: (2, 2),
        4: (2, 2),
        5: (3, 2),
        9: (3, 3),
    }.items():
        arr = png_array(chips.sheet([(f"Step {i}", tile) for i in range(n)], out_px=8, gap=2))
        h = rows * (8 + chips.HEADER_PX) + (rows - 1) * 2
        assert arr.shape[:2] == (h, cols * 8 + (cols - 1) * 2)


def documented_example() -> type[Dataset]:
    """The `Noise` class from the dira://contracts resource, so the doc stays runnable."""
    fence = "`" * 3
    blocks = re.findall(rf"{fence}python\n(.*?){fence}", CONTRACTS, re.S)
    block = next((b for b in blocks if "class Noise(Dataset)" in b), None)
    assert block, "the contracts resource lost its Dataset example"
    ns: dict = {}
    exec(block, ns)  # noqa: S102 - the project's own documentation
    return ns["Noise"]


Noise = documented_example()


# a secondary dataset with true color but no fixed stretch; a subclass keeps its parent's name
# unless it sets one
Basemap = type("Basemap", (Noise,), {"name": "basemap", "stretch": None})


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("site", [False, True])
def test_read_tool_does_not_scan_datasets(bounded, site):
    class ReadOnlyBasemap(Dataset):
        description = "A web basemap."
        bands = {"r": "red", "g": "green", "b": "blue"}
        reads = 0

        def read(self, lon, lat, width_m, bands=None, time_indices=None, px=None):
            self.reads += 1
            self.px = px
            n = px or 1
            return np.ones((1, len(bands or self.bands), n, n), dtype=np.float32)

    ds, base = ReadOnlyBasemap(), ReadOnlyBasemap()
    ds.name = "imagery"
    ds.crs, ds.bounds = Noise.crs, Noise.bounds
    if bounded:
        base.crs, base.bounds = ds.crs, ds.bounds
    ll = _site(ds)
    tool = read.tools([ds, base], 1.0, ll if site else None)["read"]
    assert ds.reads == base.reads == 0
    assert "Missing pixels render black." in (tool.__doc__ or "")
    table = tool(dataset=base.name, lon=ll[0], lat=ll[1])
    assert "n_px" in table and base.reads == 1
    assert "n_px" in tool(lon=ll[0], lat=ll[1]) and ds.reads == 1
    tool(dataset=base.name, lon=ll[0], lat=ll[1], buffer=50_000)  # 100 km: no cap, 448 px
    assert base.reads == 2 and base.px == read.OUT_PX


def test_minimal_custom_dataset_passes_check():
    ds, base = Noise(), Basemap()
    assert (ds.name, base.name) == ("noise", "basemap")
    ll = _site(ds)
    assert has_data(ds, *ll, 10.0) and -77 < ll[0] < -75 and 38 < ll[1] < 39
    encoder = type(
        "Means",
        (Encoder,),
        {
            "layout": Layout.over(ds.crs, ds.bounds, 10.0),
            "encode": lambda self, r, c, h, w: np.zeros((h * w, 1), np.float32),
        },
    )()
    assert encoder.layout.height == encoder.layout.width == 64
    pipeline = Pipeline("t", CLASSES, [ds, base], encoder, Forest(), [LeastSure()], COLORS)
    assert pipeline.unit_m == 10.0  # the encoder's map pixel
    out = {"timings": {}}
    site = check._dataset(pipeline, out)
    assert out["dataset"]["crs"] == "EPSG:32618" and out["dataset"]["region_m"] == 640.0
    read_ = at_site(read.tools(pipeline.datasets, pipeline.unit_m, site)["read"], *site)
    img = read_(dataset="basemap", buffer=4 * pipeline.unit_m)
    assert len(img) == 2 and "true color" in img[0]
    assert len(read_().splitlines()) == 2


def test_every_dataset_is_described_and_a_later_time_stack_reads_by_date(world, tmp_path):
    ds = World(world)
    kind = type("Stack", (World,), {"name": "stack", "site_only": True})
    stack = kind(rasters.stack(tmp_path / "st.tif"))
    stack.bands = {k: f"band {k[1:]} reflectance" for k in stack.bands}
    tool = read.tools([ds, stack], 10.0, _site(ds))["read"]
    doc = tool.__doc__ or ""
    first, second = (x for x in doc.splitlines() if x.startswith("- "))
    assert first.startswith(f'- "{ds.name}" (default): ') and "One image, no dates." in first
    assert "Only at your site." in second and "b0 band 0 reflectance" in second
    assert "2024-06-01, 2024-06-15, 2024-07-01" in second
    # one labeled square for the run, stated once, not per dataset
    assert doc.count(" m across") == 1 and "The square to label is 10 m across" in doc
    assert "buffer up to" not in doc
    assert "period, for a dataset with dates:" in doc
    assert {"period", "stat"} <= set(inspect.signature(tool).parameters)
    read_ = at_site(tool, *_site(ds))
    assert len(read_(dataset="stack", period=["2024-06-15"]).splitlines()) == 2
    assert read_(dataset="stack", expression="b0", stat="peak").startswith("peak of b0")
    for bad in ({"period": ["2024-06-15"]}, {"stat": "mean"}):
        with pytest.raises(ValueError, match="no time axis"):
            read_(**bad)


def test_a_read_that_takes_the_io_lock_itself_does_not_deadlock():
    from dira import IO_LOCK

    def read(self, *a, **kw):
        assert IO_LOCK.acquire(timeout=2), "IO_LOCK is not reentrant: DIRA holds it here"
        try:
            return Noise.read(self, *a, **kw)
        finally:
            IO_LOCK.release()

    Locked = type("Locked", (Noise,), {"read": read})
    ds = Locked()
    assert has_data(ds, *_site(ds), 10.0)


def test_the_labeled_square_is_a_run_setting():
    ds = Noise()
    with pytest.raises(ValueError, match="give unit_m"):
        Pipeline("t", CLASSES, [ds], samplers=[LeastSure()])
    assert Pipeline("t", CLASSES, [ds], samplers=[LeastSure()], unit_m=30).unit_m == 30.0
    with pytest.raises(ValueError, match="more than 0"):
        Pipeline("t", CLASSES, [ds], samplers=[LeastSure()], unit_m=0)
    # a map in degrees: the default square is its pixel in meters at the map's latitude
    deg = Layout.over("EPSG:4326", (-76.001, 59.999, -76.0, 60.0), 0.0001)
    assert 8.3 < deg.pixel_m < 8.4  # 11.1 m north-south, 5.6 m east-west at 60°N
    turned = Affine.translation(400000, 4300000) * Affine.rotation(45) * Affine.scale(10, -10)
    assert Layout("EPSG:32618", turned, 4, 4).pixel_m == pytest.approx(10.0)
    assert Layout("EPSG:32618", Affine(0, 10, 4e5, 10, 0, 43e5), 4, 4).pixel_m == 10.0  # 90°
