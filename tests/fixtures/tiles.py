# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The demo world cut into sow-like tiles: n x n GeoTIFFs on the world's pixel lattice,
neighbours overlapping by a pixel as sow's envelopes do, and a `.sow/grid.geojson` plan."""

from __future__ import annotations

import json
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds


def cut_world(world: Path, root: Path, n: int = 2, overlap: int = 1) -> Path:
    """Tiles under `root/cells/img/`, the plan under `root/.sow/`; returns the tile folder."""
    out = Path(root) / "cells" / "img"
    out.mkdir(parents=True, exist_ok=True)
    feats = []
    with rasterio.open(world) as src:
        step = src.width // n
        for r in range(n):
            for c in range(n):
                r0, c0 = max(r * step - overlap, 0), max(c * step - overlap, 0)
                r1, c1 = (
                    min((r + 1) * step + overlap, src.height),
                    min((c + 1) * step + overlap, src.width),
                )
                win = Window.from_slices((r0, r1), (c0, c1))
                tid = f"r{n - 1 - r:03d}_c{c:03d}"  # sow counts rows from the south
                profile = src.profile | {
                    "width": c1 - c0,
                    "height": r1 - r0,
                    "transform": src.window_transform(win),
                    "tiled": True,
                    "blockxsize": 32,
                    "blockysize": 32,
                }
                with rasterio.open(out / f"{tid}.tif", "w", **profile) as dst:
                    dst.write(src.read(window=win))
                    for i, d in enumerate(src.descriptions):
                        if d:
                            dst.set_band_description(i + 1, d)
                w, s, e, nn = transform_bounds(
                    src.crs, "EPSG:4326", *window_bounds(win, src.transform)
                )
                ring = [[w, s], [e, s], [e, nn], [w, nn], [w, s]]
                feats.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                        "properties": {"id": tid, "row": n - 1 - r, "col": c},
                    }
                )
    plan = Path(root) / ".sow" / "grid.geojson"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return out
