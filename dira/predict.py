# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The map as a GeoTIFF in the encoder's layout: band 1 the class code with the palette as a
colormap, band 2 the confidence in percent, 255 no data. It is written window by window, and
windows the map does not cover stay empty (sparse), so a large layout with a few mapped windows
makes a small file. `full_map` maps every window of the layout with an iteration's model."""

from __future__ import annotations

import json
import os
import pickle  # nosec B403
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from dira.core import part_path
from dira.layout import WINDOW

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


def to_codes(mc: np.ndarray, unc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """uint8 class codes and confidence in percent, NODATA where unmapped."""
    code = np.where(mc >= 0, mc, NODATA).astype(np.uint8)
    conf = np.where(np.isfinite(unc), np.round((1.0 - unc) * 100), NODATA).astype(np.uint8)
    conf[code == NODATA] = NODATA
    return code, conf


@contextmanager
def map_file(path: Path, layout, classes: list[str], colors: list[str] | None, tags: dict):
    """An open GeoTIFF over `layout`, written beside `path` and moved into place on success."""
    import rasterio

    tmp = part_path(path)
    profile = dict(
        driver="GTiff",
        width=layout.width,
        height=layout.height,
        count=2,
        dtype="uint8",
        nodata=NODATA,
        crs=layout.crs,
        transform=layout.transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        sparse_ok=True,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(tmp, "w", **profile) as dst:
        yield dst
        class_band(dst, 1, classes, colors)
        dst.set_band_description(2, "confidence of the mapped class, percent")
        dst.update_tags(classes=json.dumps(classes), **{k: str(v) for k, v in tags.items()})
    os.replace(tmp, path)


def write_window(dst, layout, window, pixels: np.ndarray, map_class, unc) -> None:
    """The mapped `pixels` (flat ids inside `window`) and their classes into the file."""
    from rasterio.windows import Window

    r0, c0, h, w = window
    rows, cols = np.divmod(np.asarray(pixels, dtype=np.int64), layout.width)
    mc = np.full((h, w), -1, dtype=np.int16)
    un = np.full((h, w), np.nan, dtype=np.float32)
    mc[rows - r0, cols - c0] = map_class
    un[rows - r0, cols - c0] = unc
    code, conf = to_codes(mc, un)
    win = Window.from_slices((r0, r0 + h), (c0, c0 + w))
    dst.write(code, 1, window=win)
    dst.write(conf, 2, window=win)


def by_window(layout, pixels: np.ndarray) -> dict[tuple, np.ndarray]:
    """The positions in `pixels` grouped by the layout window holding each."""
    rows, cols = np.divmod(np.asarray(pixels, dtype=np.int64), layout.width)
    keys = (rows // WINDOW) * (layout.width // WINDOW + 1) + cols // WINDOW
    out: dict[tuple, np.ndarray] = {}
    order = np.argsort(keys, kind="stable")
    bounds = np.flatnonzero(np.diff(keys[order])) + 1
    for part in np.split(order, bounds) if len(order) else []:
        out[layout.window_of(int(pixels[part[0]]))] = part
    return out


def full_map(project, t: int, out: Path) -> Path:
    """Every window of the layout mapped with iteration `t`'s model, into `out`."""
    from dira import domain
    from dira.train import MODEL

    pipeline, lay = project.pipeline, project.layout
    model = pickle.loads((project.it_dir(t) / MODEL).read_bytes())  # nosec B301
    windows = lay.windows()
    tags = {"iteration": t, "dira": project.meta["name"], "full": True}
    with map_file(out, lay, pipeline.classes, pipeline.colors, tags) as dst:
        for i, w in enumerate(windows):
            project.progress(stage="full map", mapped=[i, len(windows)])
            if domain.feature_path(project.root, w).exists():
                pixels, F = domain.window_features(project.root, pipeline.encoder, w)
            else:  # not kept: a full map of a large layout must not fill the disk with features
                F = np.asarray(pipeline.encoder.encode(*w), dtype=np.float32)
                ok = ~np.isnan(F).all(1)
                rows, cols = np.divmod(np.flatnonzero(ok), w[3])
                pixels, F = (w[0] + rows) * lay.width + w[1] + cols, F[ok]
            P = model.predict_proba(F) if len(F) else np.zeros((0, len(pipeline.classes)))
            write_window(dst, lay, w, pixels, P.argmax(1), 1.0 - P.max(1))
    return out
