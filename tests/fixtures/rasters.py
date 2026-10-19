# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Small GeoTIFFs for the tests: a writer and awkward inputs (non-square with nodata, a time
stack)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio import CRS
from rasterio.transform import from_origin


def write(
    path: Path,
    data: np.ndarray,
    epsg: int | None = 32618,
    res: float = 2.5,
    origin: tuple[float, float] = (400000.0, 4300000.0),
    nodata: float | None = None,
    tiled: bool = False,
    descriptions: tuple[str, ...] | None = None,
) -> Path:
    path = Path(path)
    count, height, width = data.shape
    profile = dict(
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=data.dtype.name,
        crs=CRS.from_epsg(epsg) if epsg else None,
        transform=from_origin(origin[0], origin[1], res, res),
        nodata=nodata,
    )
    if tiled:
        profile |= dict(tiled=True, blockxsize=min(256, width), blockysize=min(256, height))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        for i, d in enumerate(descriptions or ()):
            dst.set_band_description(i + 1, d)
    return path


def multiband(
    path: Path, width: int = 300, height: int = 200, nodata: int = 0, seed: int = 1
) -> Path:
    """Four uint16 bands, non-square, a nodata block in the top-left corner."""
    rng = np.random.default_rng(seed)
    data = (rng.random((4, height, width)) * 1000 + 1).astype(np.uint16)
    data[:, : height // 5, : width // 5] = nodata
    return write(path, data, nodata=nodata)


DATES = [f"2024-{m:02d}-{d}" for m in range(6, 10) for d in ("01", "15")]


def stack(
    path: Path,
    n_times: int = 3,
    n_bands: int = 4,
    width: int = 64,
    height: int = 64,
    nodata: int = 0,
    seed: int = 3,
    descriptions: bool = True,
    tiled: bool = True,
) -> Path:
    """A time-major stack, planes "{date}_b{k}" over `DATES`: the first date misses its top-left
    quarter and the third a top-left sixteenth, so the second is the clearest; unit values grow
    by 100 per date."""
    rng = np.random.default_rng(seed)
    data = np.zeros((n_times * n_bands, height, width), dtype=np.uint16)
    for t in range(n_times):
        for k in range(n_bands):
            plane = rng.random((height, width)) * 100 + 1 + 100 * t + 1000 * k
            data[t * n_bands + k] = plane
    data[:n_bands, : height // 2, : width // 2] = nodata
    data[2 * n_bands : 3 * n_bands, : height // 4, : width // 4] = nodata
    names = tuple(f"{DATES[t]}_b{k}" for t in range(n_times) for k in range(n_bands))
    return write(
        path,
        data,
        res=10.0,
        nodata=nodata,
        tiled=tiled,
        descriptions=names if descriptions else None,
    )
