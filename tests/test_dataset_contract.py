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

from dira import check, chips, read
from dira.core import Encoder, Pipeline
from dira.dataset import Dataset
from dira.mcp_server import CONTRACTS
from tests.fixtures import at_site, is_red, png_array, rasters
from tests.fixtures.parts import CLASSES, COLORS, Forest, LeastSure, UnitMeans, World


@pytest.fixture(scope="module", params=["demo", "multiband", "stack"])
def pipeline(request, world, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    if request.param == "demo":
        ds = World(world, 10.0, stretch=(0, 255))
    elif request.param == "stack":
        ds = World(rasters.stack(root / "st.tif"))
    else:
        ds = World(rasters.multiband(root / "mb.tif"), 10.0)
    return Pipeline("t", CLASSES, [ds], UnitMeans(ds), Forest(), [LeastSure()], COLORS)


def _unit(ds: Dataset) -> int:
    return int(ds.valid_units[0])


def _steps(ds: Dataset) -> int:
    return len(ds.times) if ds.times else 1


def test_declaration(pipeline):
    ds = pipeline.dataset
    assert isinstance(ds, Dataset) and ds.description and ds.bands and ds.unit_m > 0
    assert ds.n_units == pipeline.n_units == ds.side * ds.side
    assert len(ds.tile_ids()) == ds.n_tiles == int(ds.tiles_side) ** 2
    assert ds.tile_of([0, ds.n_units - 1]).tolist() == [ds.tile_ids()[0], ds.tile_ids()[-1]]
    assert ds.true_color is None or set(ds.true_color) <= set(ds.bands)
    doc = read.tools(pipeline.datasets, _unit(ds))["read"].__doc__ or ""
    assert "truth" not in doc.lower() and all(b in doc for b in ds.bands)
    ll = ds.center(_unit(ds))
    assert ds.read(*ll, ds.side * ds.unit_m, None, [0], 32).shape == (1, len(ds.bands), 32, 32)
    assert ds.read(*ll, 7 * ds.unit_m, [list(ds.bands)[-1]]).shape[:2] == (_steps(ds), 1)
    h, w = ds.grid_shape()
    assert h <= ds.side and w <= ds.side and ds.unit_transform is not None


def test_read_shapes(pipeline):
    ds = pipeline.dataset
    u = _unit(ds)
    for w in (ds.unit_m, 7 * ds.unit_m, 40 * ds.unit_m):
        arr = ds.read(*ds.center(u), w, None)
        assert arr.dtype == np.float32 and arr.shape[:2] == (_steps(ds), len(ds.bands))
        assert arr.shape[2] == arr.shape[3] > 0


def test_read_default_image_is_outlined_at_the_center(pipeline):
    ds = pipeline.dataset
    u = _unit(ds)
    tool = read.tools(pipeline.datasets, u)["read"]
    read_ = at_site(tool, ds, u)
    one = {"period": [ds.times[0]]} if ds.times else {}  # without period every date shows
    out = read_(buffer=4 * ds.unit_m, **one)
    assert len(out) == 2 and isinstance(out[0], str) and "outlined in red" in out[0]
    arr = png_array(out[1].data)
    assert arr.shape == (read.OUT_PX, read.OUT_PX, 3)
    mid = (read.OUT_PX - 1) / 2
    ys, xs = np.nonzero(is_red(arr))
    assert len(ys) > 40
    assert abs((ys.min() + ys.max()) / 2 - mid) <= 1.5
    assert abs((xs.min() + xs.max()) / 2 - mid) <= 1.5
    assert ys.max() - ys.min() >= 8  # a hollow frame the fake labeler can sample inside
    for b in (2 * ds.unit_m, 50 * ds.unit_m):
        assert f"{2 * b:g} m across" in read_(buffer=b, **one)[0]
    params = {"bands", "buffer", "expression", "lon", "lat"}
    params |= {"period", "stat"} if ds.times else set()
    assert set(inspect.signature(tool).parameters) == params


def test_read_images_and_tables(pipeline):
    ds = pipeline.dataset
    u = _unit(ds)
    read_ = at_site(read.tools(pipeline.datasets, u)["read"], ds, u)
    names = list(ds.bands)
    b = 4 * ds.unit_m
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
        read_(period=["2024-06-01"] if ds.times is None else ["1999-01-01"])
    for bad in (
        {"bands": ["nope"]},
        {"expression": "__import__('os')"},
        {"bands": [names[0], names[0]], "buffer": b},
        {"buffer": 0},
        {"buffer": 101 * ds.unit_m},
        {"dataset": "csv"},
        {"stat": "argmax"},
    ):
        with pytest.raises(ValueError):
            read_(**bad)


def test_at_reads_another_place_like_a_labeler_there(pipeline):
    ds = pipeline.dataset
    u, v = int(ds.valid_units[0]), int(ds.valid_units[-1])
    lon, lat = ds.lonlat(v)
    read_ = read.tools(pipeline.datasets, u)["read"]
    there = at_site(read.tools(pipeline.datasets, v)["read"], ds, v)
    assert read_(lon=lon, lat=lat) == there()
    cap = read_(lon=lon, lat=lat, buffer=4 * ds.unit_m)[0]
    assert f"at lon {lon:.5f}, lat {lat:.5f}" in cap and "to label" not in cap
    with pytest.raises(ValueError, match="no .* data at"):
        read_(lon=lon, lat=lat + 1)
    with pytest.raises(ValueError, match="give both lon and lat"):
        read_(lon=lon)
    with pytest.raises(ValueError, match="give a place, lon and lat"):
        read_()
    assert read.tools(pipeline.datasets)["read"](lon=lon, lat=lat) == read_(lon=lon, lat=lat)


def test_dataset_reads_never_overlap(pipeline, monkeypatch):
    """The model may issue two `read` calls in one turn; GDAL handles are not thread-safe."""
    ds = pipeline.dataset
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()
    original = type(ds).read

    def slow(self, lon, lat, width_m, bands=None, times=None, px=None):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.02)
        out = original(self, lon, lat, width_m, bands, times, px)
        with lock:
            state["active"] -= 1
        return out

    monkeypatch.setattr(type(ds), "read", slow)
    tool = at_site(read.tools(pipeline.datasets, _unit(ds))["read"], ds, _unit(ds))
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
@pytest.mark.parametrize("unit", [None, 0])
def test_read_tool_does_not_scan_datasets(bounded, unit):
    class ReadOnlyBasemap(Dataset):
        description = "A web basemap."
        bands = {"r": "red", "g": "green", "b": "blue"}
        unit_m = 1.0
        reads = 0

        def read(self, lon, lat, width_m, bands=None, times=None, px=None):
            self.reads += 1
            n = px or 1
            return np.ones((1, len(bands or self.bands), n, n), dtype=np.float32)

    ds, base = ReadOnlyBasemap(), ReadOnlyBasemap()
    ds.name = "imagery"
    ds.crs, ds.bounds, ds.unit_m = Noise.crs, Noise.bounds, Noise.unit_m
    if bounded:
        base.crs, base.bounds, base.unit_m = ds.crs, ds.bounds, ds.unit_m
    tool = read.tools([ds, base], unit)["read"]
    assert ds.reads == base.reads == 0
    assert "Missing pixels render black." in (tool.__doc__ or "")
    ll = ds.lonlat(0)
    assert ll is not None
    table = tool(dataset=base.name, lon=ll[0], lat=ll[1])
    assert "n_px" in table and base.reads == 1
    assert "n_px" in tool(lon=ll[0], lat=ll[1]) and ds.reads == 1


def test_minimal_custom_dataset_passes_check():
    ds, base = Noise(), Basemap()
    assert (ds.name, base.name) == ("noise", "basemap")
    assert ds.n_units == 4096 and ds.n_tiles == 16 and ds.tile_units * ds.unit_m == 160.0
    assert ds.grid_shape() == (64, 64) and ds.valid is None
    xy, ll = ds.unit_xy, ds.lonlat(0)
    assert ds.tile_of([0, 4095]).tolist() == ["r0c0", "r3c3"] and xy is not None and ll is not None
    assert len(ds.units_of_tiles(["r1c2"])) == 256 and 16 * 64 + 32 in ds.units_of_tiles(["r1c2"])
    assert xy.shape == (4096, 2) and xy[0].tolist() == [400005.0, 4299995.0]
    assert -77 < ll[0] < -75 and 38 < ll[1] < 39
    encoder = type(
        "Means", (Encoder,), {"encode_all": lambda self: np.zeros((ds.n_units, 1), np.float32)}
    )()
    pipeline = Pipeline("t", CLASSES, [ds, base], encoder, Forest(), [LeastSure()], COLORS)
    out = {"timings": {}}
    u = check._dataset(pipeline, out)
    assert out["dataset"]["n_tiles"] == 16 and out["dataset"]["crs"] == "EPSG:32618"
    read_ = at_site(read.tools(pipeline.datasets, u)["read"], ds, u)
    img = read_(dataset="basemap", buffer=4 * ds.unit_m)
    assert len(img) == 2 and "true color" in img[0]
    assert len(read_().splitlines()) == 2


def test_every_dataset_is_described_and_a_later_time_stack_reads_by_date(world, tmp_path):
    ds = World(world, 10.0)
    kind = type("Stack", (World,), {"name": "stack", "site_only": True})
    stack = kind(rasters.stack(tmp_path / "st.tif"), 20.0)
    stack.bands = {k: f"band {k[1:]} reflectance" for k in stack.bands}
    u = _unit(ds)
    tool = read.tools([ds, stack], u)["read"]
    doc = tool.__doc__ or ""
    first, second = (x for x in doc.splitlines() if x.startswith("- "))
    assert first.startswith(f'- "{ds.name}" (default): ') and "One image, no dates." in first
    assert "square is 10 m across; buffer up to 1000 m." in first
    assert "Only at your site." in second and "b0 band 0 reflectance" in second
    assert "2024-06-01, 2024-06-15, 2024-07-01" in second
    assert "square is 20 m across; buffer up to 2000 m." in second
    assert "period, for a dataset with dates:" in doc
    assert {"period", "stat"} <= set(inspect.signature(tool).parameters)
    read_ = at_site(tool, ds, u)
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
    assert ds.valid is None and len(ds.units_of_tiles(["r0c0"])) == 256
