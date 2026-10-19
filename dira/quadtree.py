# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The quadtree over a grid region: zoom 0 is the whole box; every view splits into quadrants
1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right, and a path such as "2/4/1" names a view.
Pure geometry between paths, unit-square fractions and unit ids; a leaf is about LEAF_UNITS wide."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from dira.dataset import Dataset

LEAF_UNITS = 8
CENSUS_ZOOM = 2
QUADRANTS = "1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right"


def depth(side: int) -> int:
    return max(1, round(math.log2(side / LEAF_UNITS)))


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


def lonlat_at(ds: Dataset, path, x: float, y: float) -> tuple[float, float]:
    """The WGS84 point (lon, lat) `x`, `y` percent into the view at `path`."""
    fx, fy = spot(path, x, y)
    side = int(ds.side)
    lon, lat = ds.point(fy * side, fx * side)
    return float(lon), float(lat)


def unit_at(ds: Dataset, path, x: float, y: float) -> int:
    """The unit under `x`, `y` percent of the view at `path`."""
    fx, fy = spot(path, x, y)
    side = int(ds.side)
    return min(int(fy * side), side - 1) * side + min(int(fx * side), side - 1)


def grid_of_box(ds: Dataset, b: tuple[float, float, float, float]) -> np.ndarray:
    fx0, fy0, fx1, fy1 = b
    side = int(ds.side)
    r0, c0 = int(round(fy0 * side)), int(round(fx0 * side))
    r1, c1 = max(int(round(fy1 * side)), r0 + 1), max(int(round(fx1 * side)), c0 + 1)
    rows, cols = np.arange(r0, min(r1, side)), np.arange(c0, min(c1, side))
    return rows[:, None] * side + cols[None, :]


def unit_grid(ds: Dataset, path) -> np.ndarray:
    return grid_of_box(ds, box(path))


def units_across(ds: Dataset, path) -> int:
    """Units per side of a view, the width `unit_grid` would have."""
    fx0, _, fx1, _ = box(path)
    side = int(ds.side)
    c0 = int(round(fx0 * side))
    return min(max(int(round(fx1 * side)), c0 + 1), side) - c0


def imaged_share(ds: Dataset, path) -> float:
    """Share of a view's units with imagery; 1.0 when the dataset has no `valid` mask."""
    return 1.0 if ds.valid is None else float(ds.valid[unit_grid(ds, path)].mean())


def center_unit(ds: Dataset, path) -> int:
    g = unit_grid(ds, path)
    return int(g[g.shape[0] // 2, g.shape[1] // 2])


def unit_frac(side: int, unit: int) -> tuple[float, float]:
    """The unit's centre as fractions of the region (x right, y down)."""
    row, col = divmod(int(unit), side)
    return (col + 0.5) / side, (row + 0.5) / side


def path_of_unit(ds: Dataset, unit: int, zoom: int) -> str:
    fx, fy = unit_frac(int(ds.side), unit)
    q: list[int] = []
    fx0, fy0, fx1, fy1 = 0.0, 0.0, 1.0, 1.0
    for _ in range(zoom):
        mx, my = (fx0 + fx1) / 2, (fy0 + fy1) / 2
        right, down = fx >= mx, fy >= my
        q.append(1 + int(right) + 2 * int(down))
        fx0, fx1 = (mx, fx1) if right else (fx0, mx)
        fy0, fy1 = (my, fy1) if down else (fy0, my)
    return join(q)


def unit_box(ds: Dataset, unit: int, path, out_px: int) -> tuple[float, float, float, float]:
    fx0, fy0, fx1, fy1 = box(path)
    side = int(ds.side)
    row, col = divmod(int(unit), side)
    sx, sy = out_px / (fx1 - fx0), out_px / (fy1 - fy0)
    x0, y0 = (col / side - fx0) * sx, (row / side - fy0) * sy
    return x0, y0, ((col + 1) / side - fx0) * sx, ((row + 1) / side - fy0) * sy


def census(ds: Dataset, units: np.ndarray, codes: np.ndarray, classes: list[str]) -> list[str]:
    """Labels per zoom-CENSUS_ZOOM view by class, fullest first, then how many views are empty."""
    by_path: dict[str, Counter] = {}
    for u, c in zip(units, codes):
        if c >= 0:
            by_path.setdefault(path_of_unit(ds, int(u), CENSUS_ZOOM), Counter())[classes[c]] += 1
    out = []
    for q in sorted(by_path, key=lambda p: (-sum(by_path[p].values()), p)):
        parts = ", ".join(f"{k} {v}" for k, v in by_path[q].most_common())
        out.append(f"{q}: {sum(by_path[q].values())} labels ({parts})")
    n_views = 4**CENSUS_ZOOM
    if n_views - len(by_path):
        out.append(f"{n_views - len(by_path)} of the {n_views} views hold no label yet")
    return out or ["no labels yet"]
