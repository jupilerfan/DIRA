# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The quadtree over the region: zoom 0 is the square around the dataset's bounds, from their
top-left corner; every view splits into quadrants 1 top-left, 2 top-right, 3 bottom-left,
4 bottom-right, and a path such as "2/4/1" names a view. Pure geometry between paths, fractions
of the square and WGS84 places; a leaf is about LEAF_UNITS labeled squares (`Pipeline.unit_m`)
wide."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from dira.dataset import Dataset

LEAF_UNITS = 8
CENSUS_ZOOM = 2
QUADRANTS = "1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right"


def square(ds: Dataset) -> tuple[float, float, float]:
    """(west, north, size): the square around the region's bounds, in `crs` units."""
    if ds.bounds is None or ds.crs is None:
        raise ValueError(
            f"{ds.name} declares no region: the pipeline's dataset needs crs and bounds"
        )
    west, south, east, north = (float(v) for v in ds.bounds)
    return west, north, max(east - west, north - south)


def depth(ds: Dataset, unit_m: float) -> int:
    """The leaf zoom: about LEAF_UNITS labeled squares, `unit_m` wide, across a leaf."""
    return max(1, round(math.log2(max(square(ds)[2] / float(unit_m), 1) / LEAF_UNITS)))


def parse(path) -> tuple[int, ...]:
    if isinstance(path, (tuple, list)):
        parts = [str(p) for p in path]
    else:
        parts = [p.strip() for p in str(path or "").split("/") if p.strip()]
    if any(p not in ("1", "2", "3", "4") for p in parts):
        raise ValueError('path is quadrant digits 1-4 joined by "/", e.g. "2/4/1"')
    return tuple(int(p) for p in parts)


def join(q: Sequence[int]) -> str:
    return "/".join(str(x) for x in q)


def box(path) -> tuple[float, float, float, float]:
    fx0, fy0, fx1, fy1 = 0.0, 0.0, 1.0, 1.0
    for q in parse(path):
        mx, my = (fx0 + fx1) / 2, (fy0 + fy1) / 2
        fx0, fx1 = (fx0, mx) if q in (1, 3) else (mx, fx1)
        fy0, fy1 = (fy0, my) if q in (1, 2) else (my, fy1)
    return fx0, fy0, fx1, fy1


def spot(path, x: float, y: float) -> tuple[float, float]:
    """The point `x`, `y` percent from the left and top of the view at `path`, as fractions of
    the region (x right, y down); a ValueError outside 0..100."""
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        raise ValueError("x and y must be numbers, percent 0..100 of the view") from None
    if not (0 <= x <= 100 and 0 <= y <= 100):
        raise ValueError("x and y are percent from the left and top of the view, 0..100")
    fx0, fy0, fx1, fy1 = box(path)
    return fx0 + (fx1 - fx0) * x / 100, fy0 + (fy1 - fy0) * y / 100


def lonlat_of(ds: Dataset, fx: float, fy: float) -> tuple[float, float]:
    """The WGS84 place at fractions `fx`, `fy` of the region's square."""
    from rasterio.warp import transform

    west, north, size = square(ds)
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [west + fx * size], [north - fy * size])
    return float(lon), float(lat)


def lonlat_at(ds: Dataset, path, x: float, y: float) -> tuple[float, float]:
    """The WGS84 place `x`, `y` percent into the view at `path`."""
    return lonlat_of(ds, *spot(path, x, y))


def fracs(ds: Dataset, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """(fx, fy) of WGS84 places as fractions of the region's square (x right, y down)."""
    from rasterio.warp import transform

    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    if not len(lon):
        return np.zeros(0), np.zeros(0)
    west, north, size = square(ds)
    xs, ys = transform("EPSG:4326", ds.crs, lon.tolist(), lat.tolist())
    return (np.asarray(xs) - west) / size, (north - np.asarray(ys)) / size


def inside(ds: Dataset, lon: float, lat: float) -> bool:
    """Whether the place lies inside the region's bounds."""
    from rasterio.warp import transform

    if ds.bounds is None or ds.crs is None:
        return True
    west, south, east, north = (float(v) for v in ds.bounds)
    (x,), (y,) = transform("EPSG:4326", ds.crs, [float(lon)], [float(lat)])
    return west <= x <= east and south <= y <= north


def in_view(path, fx, fy) -> np.ndarray:
    """Which fractions lie inside the view at `path`."""
    bx0, by0, bx1, by1 = box(path)
    fx, fy = np.asarray(fx), np.asarray(fy)
    return (fx >= bx0) & (fx < bx1) & (fy >= by0) & (fy < by1)


def path_of_frac(fx: float, fy: float, zoom: int) -> str:
    q: list[int] = []
    fx0, fy0, fx1, fy1 = 0.0, 0.0, 1.0, 1.0
    for _ in range(zoom):
        mx, my = (fx0 + fx1) / 2, (fy0 + fy1) / 2
        right, down = fx >= mx, fy >= my
        q.append(1 + int(right) + 2 * int(down))
        fx0, fx1 = (mx, fx1) if right else (fx0, mx)
        fy0, fy1 = (my, fy1) if down else (fy0, my)
    return join(q)


def path_at(ds: Dataset, lon: float, lat: float, zoom: int) -> str:
    """The path of the zoom-`zoom` view that holds the place."""
    fx, fy = fracs(ds, [lon], [lat])
    return path_of_frac(float(fx[0]), float(fy[0]), zoom)


def mark_box(ds: Dataset, unit_m: float, lon: float, lat: float, path, out_px: int) -> tuple:
    """(x0, y0, x1, y1) in the pixels of an `out_px` image of the view at `path`: the labeled
    square, `unit_m` wide, around the place."""
    fx0, fy0, fx1, fy1 = box(path)
    fx, fy = fracs(ds, [lon], [lat])
    half = float(unit_m) / square(ds)[2] / 2
    sx, sy = out_px / (fx1 - fx0), out_px / (fy1 - fy0)
    cx, cy = (float(fx[0]) - fx0) * sx, (float(fy[0]) - fy0) * sy
    return cx - half * sx, cy - half * sy, cx + half * sx, cy + half * sy


def census(ds: Dataset, places: np.ndarray, codes: np.ndarray, classes: list[str]) -> list[str]:
    """Labels per zoom-CENSUS_ZOOM view by class, fullest first, then how many views are empty.
    Labels outside the region, such as ones carried over from another region, are left out."""
    by_path: dict[str, Counter] = {}
    places = np.asarray(places, dtype=np.float64).reshape(-1, 2)
    fx, fy = fracs(ds, places[:, 0], places[:, 1])
    for (lon, lat), x, y, c in zip(places, fx, fy, codes):
        if c >= 0 and inside(ds, lon, lat):
            by_path.setdefault(path_of_frac(x, y, CENSUS_ZOOM), Counter())[classes[c]] += 1
    out = []
    for q in sorted(by_path, key=lambda p: (-sum(by_path[p].values()), p)):
        parts = ", ".join(f"{k} {v}" for k, v in by_path[q].most_common())
        out.append(f"{q}: {sum(by_path[q].values())} labels ({parts})")
    n_views = 4**CENSUS_ZOOM
    if n_views - len(by_path):
        out.append(f"{n_views - len(by_path)} of the {n_views} views hold no label yet")
    return out or ["no labels yet"]
