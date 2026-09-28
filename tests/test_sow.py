# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""sentinel-cli stacks read back in physical units."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import from_origin

from dira import SowSentinel1, SowSentinel2


def cube(path, bands, q):
    times = ["2024_m03", "2024_m04"]
    names = [f"{t}_{b}" for t in times for b in bands]
    arr = np.full((len(names), 64, 64), q, dtype=np.uint8)
    arr[:, 0, 0] = 0
    profile = dict(driver="GTiff", width=64, height=64, count=len(names), dtype="uint8")
    profile |= dict(crs="EPSG:32737", transform=from_origin(300000, 9800000, 10, 10), nodata=0)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        for i, n in enumerate(names, 1):
            dst.set_band_description(i, n)
    return path


def test_sow_stacks_dequantize(tmp_path):
    s2 = SowSentinel2(
        cube(tmp_path / "s2.tif", ["B02", "B03", "B04", "B08"], 128), cache_dir=tmp_path
    )
    s1 = SowSentinel1(cube(tmp_path / "s1.tif", ["VV", "VH"], 128), cache_dir=tmp_path)
    assert s2.times == ["2024_m03", "2024_m04"] and list(s2.bands) == ["b02", "b03", "b04", "b08"]
    raw = np.array([[[0, 1, 255]]] * 4, dtype=np.uint8)
    np.testing.assert_allclose(s2.planes(raw)[0, 0], [np.nan, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(s1.planes(raw[:2])[0, 0], [np.nan, -30.0, 5.0], atol=1e-5)
