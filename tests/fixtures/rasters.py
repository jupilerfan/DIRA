# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Small GeoTIFFs and Zarr stores for the tests: writers and awkward inputs (non-square with
nodata, a time stack, a time-by-band cube)."""

from __future__ import annotations

import json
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


def zarr(
    path: Path, arrays: dict[str, tuple[tuple[str, ...], np.ndarray, dict]], epsg: int = 32618
) -> Path:
    """A Zarr v3 store written by hand, as GDAL reads it: a group of uncompressed arrays of one
    chunk each, `name: (dimension names, values, attributes)`. Arrays over "y" and "x" carry the
    CRS in GDAL's `_CRS` attribute; "x" and "y" arrays of pixel centres place them."""
    path = Path(path)
    path.mkdir(parents=True)
    (path / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
    crs = {"_CRS": {"url": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}}
    for name, (dims, values, attributes) in arrays.items():
        meta = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": list(values.shape),
            "data_type": values.dtype.name,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(values.shape)}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": list(dims),
            "attributes": attributes | crs if dims[-2:] == ("y", "x") else attributes,
        }
        chunk = path / name / "c" / Path(*["0"] * values.ndim)
        chunk.parent.mkdir(parents=True)
        (path / name / "zarr.json").write_text(json.dumps(meta))
        chunk.write_bytes(values.astype(values.dtype.newbyteorder("<")).tobytes())
    return path


def cube(path: Path, n_times: int = 2, n_bands: int = 3, width: int = 5, height: int = 4) -> Path:
    """A Zarr store laid out like a mosaic of composites: one int16 array `data` over (time,
    band, y, x), 10 m pixels, and the days of its times."""
    data = np.arange(n_times * n_bands * height * width, dtype=np.int16) + 1
    x = 400000.0 + 10.0 * (np.arange(width) + 0.5)
    y = 4300000.0 - 10.0 * (np.arange(height) + 0.5)
    days = np.array([19723 + 14 * t for t in range(n_times)], dtype=np.int64)
    return zarr(path, {
        "data": (("time", "band", "y", "x"), data.reshape(n_times, n_bands, height, width), {}),
        "time": (("time",), days, {"units": "days since 1970-01-01"}),
        "band": (("band",), np.arange(n_bands, dtype=np.int16), {}),
        "y": (("y",), y, {}),
        "x": (("x",), x, {}),
    })  # fmt: skip
