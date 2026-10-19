# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Facts about imagery files for `inspect`: what each file holds, read from its header. No
reader, no grid and no suggestion: the user's Dataset decides how to read the files."""

from __future__ import annotations

import glob
import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RASTER = {".tif", ".tiff", ".vrt", ".jp2", ".nc"}
LISTED = 20  # files described in full; the rest only count


def files(path: Path) -> Iterator[Path]:
    """The raster files of a file, a folder (searched recursively) or a glob pattern; `{id}` in
    a pattern matches anything."""
    text = str(path).replace("{id}", "*")
    if any(c in text for c in "*?["):
        return (Path(p) for p in glob.iglob(text, recursive=True) if Path(p).is_file())
    if path.is_dir():
        return (p for p in path.rglob("*") if p.suffix.lower() in RASTER and p.is_file())
    return iter([path] if path.exists() else [])


def res_m(src) -> float:
    if src.crs is None or not src.crs.is_geographic:
        return float(abs(src.res[0]))
    lat = (src.bounds.bottom + src.bounds.top) / 2
    return float((abs(src.res[0]) * math.cos(math.radians(lat)) + abs(src.res[1])) / 2 * 111_320)


def describe(path: Path) -> dict:
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as src:
        wgs84 = None
        if src.crs is not None:
            wgs84 = [round(v, 5) for v in transform_bounds(src.crs, "EPSG:4326", *src.bounds)]
        tags = {k: v[:200] for k, v in src.tags().items() if not k.startswith("AREA_OR_POINT")}
        return {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "crs": str(src.crs) if src.crs is not None else None,
            "res_m": round(res_m(src), 4),
            "bounds": list(src.bounds),
            "bounds_wgs84": wgs84,
            "descriptions": list(src.descriptions),
            "tags": tags,
            "overviews": list(src.overviews(1)) if src.count else [],
            "size_mb": round(path.stat().st_size / 1e6, 1),
        }


def union(boxes: list[list[float]]) -> list[float] | None:
    if not boxes:
        return None
    w, s, e, n = zip(*boxes)
    return [min(w), min(s), max(e), max(n)]


def inspect(paths: list[Path]) -> dict:
    """The files behind `paths`: the first `LISTED` described, every one counted, and their
    WGS84 bounds together (from the described files)."""
    found: list[Path] = []
    empty = []
    for p in paths:
        hits = sorted(files(p))
        found += hits
        if not hits:
            empty.append(str(p))
    with ThreadPoolExecutor(8) as ex:  # headers on a network mount take a round trip each
        read = list(ex.map(_describe, found[:LISTED]))
    described = [d for d in read if "error" not in d]
    return {
        "files": described,
        "n_files": len(found),
        "bounds_wgs84": union([f["bounds_wgs84"] for f in described if f["bounds_wgs84"]]),
        "not_found": empty,
        "unreadable": [d["error"] for d in read if "error" in d],
    }


def _describe(path: Path) -> dict:
    try:
        return describe(path)
    except Exception as exc:  # a file the header reader cannot open is a fact too
        return {"error": f"{path}: {type(exc).__name__}: {exc}"}
