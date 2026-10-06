# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A time-major GeoTIFF stack gives `RasterDataset` a time axis: detected from descriptions or
tags, read per step, viewed at the clearest step, and served by the `read` tool with `period`
and `stat`."""

import inspect
import json

import numpy as np
import pytest
import rasterio

from dira import config, pipelinefile, raster, read
from dira.spatial import square_of
from tests.fixtures import rasters

CLASSES = ["crop", "grass", "water"]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    root = tmp_path_factory.mktemp("stack")
    path = rasters.stack(root / "st.tif")
    return raster.RasterDataset(path, cache_dir=root / "cache")


def _unit(ds) -> int:
    return int(ds.valid_units[len(ds.valid_units) // 2])


def test_layout_detection():
    names = [f"d{t}_b{k}" for t in range(3) for k in range(4)]
    assert raster.stack_layout(names) == (["d0", "d1", "d2"], ["b0", "b1", "b2", "b3"])
    assert raster.stack_layout(["r", "g", "b"]) is None
    assert raster.stack_layout(["a_x", "a_y", "b_x", "c_y"]) is None  # prefixes do not repeat
    assert raster.stack_layout(["a_x", "a_y"]) is None  # one time step is static
    assert raster.stack_layout(["a_x", "b_x", "a_y", "b_y"]) is None  # band-major
    tags = {"biweeks": json.dumps(["w1", "w2"]), "bands": json.dumps(["B02", "B03"])}
    assert raster.stack_layout([None] * 4, tags) == (["w1", "w2"], ["B02", "B03"])
    assert raster.stack_layout([None] * 5, tags) is None  # tags must multiply to the count


def test_stack_dataset_reads_per_step(stack):
    ds = stack
    assert ds.times == ["d0", "d1", "d2"] and list(ds.bands) == ["b0", "b1", "b2", "b3"]
    assert "4 bands (b0, b1, b2, b3) x 3 time steps (d0 to d2)" in ds.description
    u = _unit(ds)
    arr = ds.read(*ds.center(u), 7 * ds.unit_m, None)
    assert arr.shape == (3, 4, 7, 7) and arr.dtype == np.float32
    means = np.nanmean(arr, axis=(1, 2, 3))
    assert np.all(np.diff(means) > 50)  # values grow by 100 per step
    assert np.allclose(ds.read(*ds.center(u), 7 * ds.unit_m, times=[2])[0], arr[2], equal_nan=True)
    two = ds.read(*ds.center(u), 7 * ds.unit_m, ["b3", "b1"])
    assert np.allclose(two, arr[:, [3, 1]], equal_nan=True)
    reg = ds.read(*square_of(ds, ""), None, [0, 2], 32)
    assert reg.shape == (2, 4, 32, 32)
    assert np.isnan(reg[0, 0]).mean() == pytest.approx(0.25, abs=0.02)  # step 0's quarter
    assert np.isnan(reg[1, 0]).mean() == pytest.approx(1 / 16, abs=0.02)


def test_a_single_image_shows_the_clearest_step(stack):
    ds = stack
    lon, lat, width = square_of(ds, "")
    assert read.clearest_row(ds, (lon, lat), width) == 1
    assert ds.valid is None  # the clearest step is fully imaged


def test_explicit_times_and_bands(tmp_path):
    plain = rasters.stack(tmp_path / "plain.tif", descriptions=False)
    ds = raster.RasterDataset(plain, times=["a", "b", "c"], bands=list("wxyz"), cache_dir=tmp_path)
    assert ds.times == ["a", "b", "c"] and list(ds.bands) == list("wxyz")
    assert raster.RasterDataset(plain, cache_dir=tmp_path).times is None  # nothing to detect
    with pytest.raises(ValueError, match="do not split"):
        raster.RasterDataset(plain, times=list("abcde"), cache_dir=tmp_path)
    with pytest.raises(ValueError, match="band names"):
        raster.RasterDataset(plain, times=["a", "b", "c"], bands=["w"], cache_dir=tmp_path)


def test_plane_order_hook(stack, tmp_path):
    class Reversed(raster.RasterDataset):
        def plane_index(self, t, b):
            return (len(self.times or []) - 1 - t) * self.n_bands + b + 1

    rev = Reversed(stack.source, cache_dir=tmp_path)
    lon, lat = stack.center(_unit(stack))
    a = stack.read(lon, lat, 3 * stack.unit_m, times=[0])
    b = rev.read(lon, lat, 3 * rev.unit_m, times=[2])
    assert np.allclose(a, b, equal_nan=True)


def test_prepare_keeps_tags_and_descriptions(tmp_path):
    tags = {"qc": json.dumps({"d0": {"valid_frac": 0.5}}), "recipe": "test"}
    untiled = rasters.stack(tmp_path / "untiled.tif", tags=tags, tiled=False)
    out = raster.prepare(untiled, tmp_path / "cache")
    assert out != untiled
    with rasterio.open(out) as src:
        assert src.descriptions[5] == "d1_b1" and json.loads(src.tags()["qc"]) == {
            "d0": {"valid_frac": 0.5}
        }
    assert raster.RasterDataset(untiled, cache_dir=tmp_path / "cache").times == ["d0", "d1", "d2"]


def test_read_tool_serves_the_series(stack):
    ds = stack
    u = _unit(ds)
    read_ = read.tools([ds], u)["read"]
    assert {"period", "stat"} <= set(inspect.signature(read_).parameters)
    lines = read_().splitlines()
    assert len(lines) == 4 and lines[0].split()[:2] == ["t", "time"] and "valid" not in lines[0]
    assert lines[2].split()[:2] == ["2", "d1"]
    mean = read_(stat="mean").splitlines()
    assert len(mean) == 4 and mean[0].startswith("mean of b0 over time steps 1..3")
    peak = read_(stat="peak", expression="b1 - b0", period=[2, 3])
    assert peak.startswith("peak of b1 - b0 over time steps 2..3 = ")
    both = read_(buffer=4 * ds.unit_m, period=[1, 2])
    assert "steps left to right" in both[0] and "Step 1 (d0), Step 2 (d1)" in both[0]
    every = read_(buffer=4 * ds.unit_m)  # without period, every step
    assert "Step 1 (d0), Step 2 (d1), Step 3 (d2)" in every[0]
    doc = read.describe([ds], u)
    assert "Time steps 1..3: step 1 is d0, step 3 is d2." in doc
    with pytest.raises(ValueError):
        read_(period=[9])


def test_inspect_reports_the_stack(stack):
    info = raster.inspect(stack.source)
    assert info["stack"] == {
        "times": ["d0", "d1", "d2"],
        "bands": ["b0", "b1", "b2", "b3"],
        "n_times": 3,
    }
    assert info["bands"] == ["b0", "b1", "b2", "b3"] and info["descriptions"][4] == "d1_b0"


def test_template_pipeline_carries_the_time_axis(stack, tmp_path):
    home = tmp_path / "dira"
    project = {"image": str(stack.source), "classes": CLASSES, "times": ["d0", "d1", "d2"]}
    config.save(home, project=project)
    cfg = config.load(home)
    assert cfg.project["times"] == ["d0", "d1", "d2"]  # a TOML list round-trips
    assert pipelinefile.write_template(cfg)
    pipeline = pipelinefile.load_pipeline(cfg)
    ds = pipeline.dataset
    assert ds.times == ["d0", "d1", "d2"] and list(ds.bands) == ["b0", "b1", "b2", "b3"]
    F = pipeline.encoder.encode_all()
    assert F.shape == (64 * 64, 36)  # mean, std and neighbour mean of every plane
    missing = np.isnan(np.asarray(F))
    assert missing.any() and not missing.all(axis=1).any()  # step 0's cloud, never a whole unit


def test_window_tags_read(tmp_path):
    """Comma-separated `windows` and `bands` tags, a nested `qc` table, a per-plane `window` tag."""
    from dira.tiles import single_window

    times, bands = ["2024_m03", "2024_m04"], ["B02", "B03"]
    tags = {"windows": ",".join(times), "bands": ",".join(bands)}
    tags["qc"] = json.dumps({"windows": {"2024_m03": {"valid_frac": 0.25}}})
    names = tuple(f"{t}_{b}" for t in times for b in bands)
    s2 = rasters.write(
        tmp_path / "s2.tif", np.ones((4, 64, 64), np.int16), descriptions=names, tags=tags
    )
    ds = raster.RasterDataset(s2, cache_dir=tmp_path)
    assert ds.times == times and list(ds.bands) == ["b02", "b03"]
    assert ds.qc["2024_m03"]["valid_frac"] == 0.25
    dem = np.ones((2, 64, 64), np.int16)
    dem = rasters.write(
        tmp_path / "dem.tif", dem, descriptions=("static_elevation", "static_slope")
    )
    with rasterio.open(dem, "r+") as dst:
        for i in (1, 2):
            dst.update_tags(i, window="static")
    with rasterio.open(dem) as src:
        assert single_window(src) == ["elevation", "slope"]
