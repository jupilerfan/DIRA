# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The built-in source datasets: a stack whose band descriptions name a sensor's bands gets
canonical names, physical units, true color, a fixed stretch and the `qc` columns with no code;
`inspect` recognises the source and `setup` renders a pipeline.py that builds it."""

import re
from pathlib import Path

import numpy as np
import pytest
import rasterio

from dira import config, datasets, pipelinefile, raster, read
from dira.datasets import Landsat7, Landsat8, Sentinel1, Sentinel2
from dira.pipelinefile import load_pipeline
from tests.fixtures import rasters
from tests.fixtures.rasters import S2_KEYS as KEYS
from tests.fixtures.rasters import s2_stack as s2

BUNGOMA = Path(__file__).resolve().parents[1] / "experiments" / "data" / "bungoma" / "_raw" / "cogs"


def landsat(path: Path, names, n_times=1) -> Path:
    rng = np.random.default_rng(6)
    data = (rng.random((n_times * len(names), 32, 32)) * 20000 + 7000).astype(np.uint16)
    descs = tuple(f"2023_{m:02d}_{b}" for m in range(6, 6 + n_times) for b in names)
    if n_times == 1:
        descs = tuple(names)
    return rasters.write(path, data, res=30.0, nodata=0, descriptions=descs)


def s1(path: Path) -> Path:
    rng = np.random.default_rng(7)
    data = (rng.random((4, 64, 64)) * 0.5 + 0.01).astype(np.float32)
    data[:, 0, 0] = 0.0
    names = tuple(f"2023_{m:02d}_{b}" for m in (6, 7) for b in ("VV", "VH"))
    return rasters.write(path, data, res=10.0, tiled=True, descriptions=names)


def test_sentinel2_declares_bands_units_and_quality(tmp_path):
    ds = Sentinel2(s2(tmp_path / "s2.tif"), cache_dir=tmp_path / "cache")
    assert ds.name == "sentinel2" and ds.times == KEYS
    assert list(ds.bands) == ["b02", "b03", "b04", "b08"] and ds.bands["b08"] == "NIR 842 nm"
    assert ds.true_color == ("b04", "b03", "b02") and tuple(ds.stretch) == (0.0, 0.3)
    assert ds.description.startswith("Sentinel-2 L2A surface reflectance (0 to 1), 10 m.")
    raw = np.array([0, 1000, 5000, 10000], dtype=np.uint16).reshape(4, 1, 1)
    scaled = ds.planes(raw)[:, 0, 0]
    assert np.isnan(scaled[0]) and np.allclose(scaled[1:], [0.1, 0.5, 1.0])
    u = int(ds.valid_units[len(ds.valid_units) // 2])
    with rasterio.open(ds.path) as src:
        row, col = divmod(u, ds.side)
        px = src.read(ds._indexes(1), window=((row, row + 1), (col, col + 1)))[:, 0, 0]
    win = ds.window(u, ds.unit_m, [1])
    assert win.shape == (1, 4, 1, 1) and np.allclose(win[0, :, 0, 0], px * 1e-4)
    assert ds.default_times(u) == [1]  # the highest valid_frac, not the mask's share
    assert ds.quality(u) == {"scenes": [2, 4, 1], "valid": [0.8, 0.97, 0.5]}
    table = read.tools([ds], u)["read"]()
    assert "scenes" in table.splitlines()[0] and re.search(r"\b0\.\d{3}\b", table)


def full_data(n: int) -> np.ndarray:
    return (np.random.default_rng(8).random((n, 16, 16)) * 5000).astype(np.uint16)


def test_sentinel2_without_descriptions_takes_the_declared_order(tmp_path):
    full = rasters.write(tmp_path / "full.tif", full_data(13), res=10.0)
    ds = Sentinel2(full, cache_dir=tmp_path / "cache")
    assert list(ds.bands) == list(datasets.sentinel.S2) and ds.times is None
    assert ds.bands["scl"].endswith("(not scaled)") and ds.planes(np.full((13, 1, 1), 7))[12] == 7
    with pytest.raises(ValueError, match="no band descriptions"):
        Sentinel2(s2(tmp_path / "bare.tif", descriptions=False), cache_dir=tmp_path / "cache")
    odd = rasters.write(
        tmp_path / "odd.tif", full_data(3), res=10.0, descriptions=("B02", "B03", "FOO")
    )
    with pytest.raises(ValueError, match=r"does not know bands \['foo'\]"):
        Sentinel2(odd, cache_dir=tmp_path / "cache")


def test_landsat_uses_sensor_neutral_names_and_c2l2_scaling(tmp_path):
    oli = ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST_B10", "QA_PIXEL")
    ds = Landsat8(landsat(tmp_path / "l8.tif", oli), cache_dir=tmp_path / "cache")
    assert list(ds.bands) == ["blue", "green", "red", "nir", "swir2", "thermal", "qa_pixel"]
    assert ds.true_color == ("red", "green", "blue") and ds.times is None
    raw = np.full((7, 1, 1), 20000, dtype=np.uint16)
    out = ds.planes(raw)[:, 0, 0]
    assert np.allclose(out[:5], 0.0000275 * 20000 - 0.2)
    assert np.isclose(out[5], 0.00341802 * 20000 + 149) and out[6] == 20000
    stack = Landsat8(landsat(tmp_path / "l8s.tif", oli, n_times=2), cache_dir=tmp_path / "cache")
    assert stack.times == ["2023_06", "2023_07"] and list(stack.bands)[:2] == ["blue", "green"]
    tm = Landsat7(landsat(tmp_path / "l7.tif", ("SR_B1", "SR_B2", "SR_B3", "SR_B4")))
    assert list(tm.bands) == ["blue", "green", "red", "nir"] and tm.name == "landsat7"
    assert "Landsat 7" in tm.description


def test_sentinel1_shows_backscatter_in_db(tmp_path):
    ds = Sentinel1(s1(tmp_path / "s1.tif"), cache_dir=tmp_path / "cache")
    assert list(ds.bands) == ["vv", "vh"] and ds.times == ["2023_06", "2023_07"]
    assert ds.true_color is None and "grayscale (vv)" in ds.description
    assert tuple(ds.stretch) == (-25.0, 0.0)
    raw = np.array([[[0.0]], [[0.1]]], dtype=np.float32)
    out = ds.planes(raw)[:, 0, 0]
    assert np.isnan(out[0]) and np.isclose(out[1], -10.0)
    with rasterio.open(ds.path) as src:
        px = src.read(ds._indexes(0), window=((10, 11), (10, 11)))[:, 0, 0]
    win = ds.window(10 * ds.side + 10, ds.unit_m, [0])
    assert np.allclose(win[0, :, 0, 0], 10 * np.log10(px))
    false = Sentinel1(ds.path, true_color=("vv", "vh", "vv"))
    assert false.true_color == ("vv", "vh", "vv")


def test_detect_names_the_sources_a_file_matches(tmp_path):
    assert datasets.detect(["B02", "B03", "B04", "B08"]) == ["sentinel2"]
    assert datasets.detect(["B8", "B08"]) == []  # two planes for one band
    assert datasets.detect(["VV", "VH"]) == ["sentinel1"]
    oli = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10"]
    assert datasets.detect(oli) == ["landsat8", "landsat9"]
    assert datasets.detect(oli, {"platform": "landsat-9"}) == ["landsat9", "landsat8"]
    tm = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST_B6"]
    assert datasets.detect(tm) == ["landsat7", "landsat5", "landsat4"]
    assert datasets.detect(["r", "g", "b"]) == [] and datasets.detect([None, None]) == []
    info = raster.inspect(s2(tmp_path / "s2.tif"))
    assert info["suggest"]["dataset"] == "sentinel2" and "dataset_candidates" not in info["suggest"]
    l8 = raster.inspect(landsat(tmp_path / "l8.tif", tuple(oli)))
    assert l8["suggest"]["dataset_candidates"] == ["landsat8", "landsat9"]


def test_setup_renders_the_source_class(tmp_path, monkeypatch):
    from dira import mcp_server
    from dira.mcp_server import ToolError

    image = s2(tmp_path / "s2.tif")
    home = tmp_path / "dira"
    config.save(home, project={"image": str(image), "classes": ["a", "b"], "dataset": "sentinel2"})
    cfg = config.load(home)
    text = pipelinefile.render(cfg)
    assert "RasterDataset" not in text
    cfg.pipeline_path.write_text(text)
    ds = load_pipeline(cfg).dataset
    assert isinstance(ds, Sentinel2) and ds.name == "sentinel2" and ds.times == KEYS
    assert pipelinefile.dataset_class(None) == "RasterDataset"
    monkeypatch.setenv("DIRA_HOME", str(home))
    with pytest.raises(ToolError, match="dataset must be one of"):
        mcp_server.setup(image=str(image), classes=["a", "b"], dataset="nope")
    with pytest.raises(ToolError, match="cannot build pipeline.py"):
        mcp_server.setup(image=str(image), classes=["a", "b"], encoder="nope")
    assert "nope" not in (home / "config.toml").read_text()  # a failed setup saves nothing


@pytest.mark.skipif(not (BUNGOMA / "s2").exists(), reason="the Bungoma stacks are not staged")
def test_bungoma_stacks_are_recognised(tmp_path):
    from dira.datasets.sentinel import S2

    s2_cog = BUNGOMA / "s2" / "r000_c003.tif"
    s1_cog = BUNGOMA / "s1_asc" / "r000_c003.tif"
    assert raster.inspect(s2_cog)["suggest"]["dataset"] == "sentinel2"
    assert raster.inspect(s1_cog)["suggest"]["dataset"] == "sentinel1"
    ds = Sentinel2(s2_cog, cache_dir=tmp_path / "cache")  # layout only: the planes are uint8
    assert ds.times is not None and len(ds.times) == 25
    assert set(ds.bands) <= set(S2) and len(ds.bands) == 9
    assert "scenes" in (ds.quality(0) or {})
    s1 = Sentinel1(s1_cog, cache_dir=tmp_path / "cache")
    assert list(s1.bands) == ["vv", "vh"] and s1.times is not None and len(s1.times) == 25
