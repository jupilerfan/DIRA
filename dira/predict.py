# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Class and confidence GeoTIFFs: the export step writes a tiled run's map tile by tile with
`write_codes`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from dira.core import part_path

NODATA = 255


def class_band(dst, band: int, classes: list[str], colors: list[str] | None) -> None:
    from dira import render

    dst.set_band_description(
        band, "class code: " + ", ".join(f"{i} {n}" for i, n in enumerate(classes))
    )
    pal = render.palette(classes, colors)
    dst.write_colormap(
        band, {i: tuple(int(v) for v in pal[i]) + (255,) for i in range(len(classes))}
    )


def write_codes(path: Path, code: np.ndarray, conf: np.ndarray, crs, transform, meta: dict) -> Path:
    """Band 1 the class code with the palette as a colormap, band 2 the confidence in percent;
    255 is no data. A COG, written beside and moved into place."""
    import rasterio

    classes = meta["classes"]
    tmp = part_path(path)
    profile = dict(
        driver="COG",
        width=code.shape[1],
        height=code.shape[0],
        count=2,
        dtype="uint8",
        nodata=NODATA,
        crs=crs,
        transform=transform,
        BLOCKSIZE=256,
        COMPRESS="DEFLATE",
        OVERVIEW_RESAMPLING="NEAREST",
    )
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(code, 1)
        dst.write(conf, 2)
        class_band(dst, 1, classes, meta.get("colors") or None)
        dst.set_band_description(2, "confidence of the mapped class, percent")
        dst.update_tags(classes=json.dumps(classes), iteration=str(meta.get("iteration", "")))
    os.replace(tmp, path)
    return path
