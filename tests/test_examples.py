# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib
from pathlib import Path

from dira import pipelinefile

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_demo_project_loads(tmp_path, monkeypatch):
    # CONTRIBUTING.md's real-run recipe starts from this project
    monkeypatch.syspath_prepend(str(EXAMPLES))
    demo = importlib.import_module("dira_examples.demo")

    world = demo.make_world(tmp_path / "demo.tif", size=64)
    cfg = demo.write_project(tmp_path / "dira", world, test=True)
    assert pipelinefile.load_pipeline(cfg).classes == demo.CLASSES


def test_a_geotiff_stack_reads_its_time_axis_from_the_time_labels_tag(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    raster = importlib.import_module("dira_examples.raster")

    labels = '["2024-06-01", "2024-07-01"]'
    got = raster.stack_layout([None] * 4, {"time_labels": labels, "bands": "red,nir"})
    assert got == (["2024-06-01", "2024-07-01"], ["red", "nir"])
    assert raster.stack_layout([None] * 4, {"times": labels, "bands": "red,nir"}) is None


def test_a_square_smaller_than_a_pixel_reads_that_pixel(tmp_path, monkeypatch):
    import numpy as np
    from rasterio.warp import transform

    from tests.fixtures.rasters import write

    monkeypatch.syspath_prepend(str(EXAMPLES))
    raster = importlib.import_module("dira_examples.raster")

    img = np.arange(1, 17, dtype=np.uint8).reshape(1, 4, 4).repeat(3, 0)
    path = write(tmp_path / "coarse.tif", img, res=30.0, descriptions=("r", "g", "b"))
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    for x, y, value in ((400045.0, 4299955.0, 6), (400060.0, 4299940.0, 11)):  # centre, corner
        (lon,), (lat,) = transform("EPSG:32618", "EPSG:4326", [x], [y])
        assert ds.read(lon, lat, 10.0).shape[-2:] == (1, 1)
        assert ds.read(lon, lat, 10.0)[0, 0, 0, 0] == value
        assert not np.isnan(ds.read(lon, lat, 10.0, px=4)).any()
