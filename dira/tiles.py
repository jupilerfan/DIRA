# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A dataset cut into tiles, for areas too large for one GeoTIFF: a `TileSource` lists the tiles
(planned and arrived) and fetches one to a local file; `TiledDataset` lays one global unit grid
over them, pinned to their shared pixel lattice, and reads any box from the tiles under it.

Nothing here holds an array over every unit. A unit is available once the tiles holding its
pixels have arrived; `FeatureStore` encodes and caches features block by block, keyed by the
versions of the tiles they read (planned ones too), so a replaced or newly arrived tile
re-encodes only the blocks it touches.

A typical layout is one GeoTIFF per tile and sensor at `tiles/<id>/<key>.tif`, all in one
CRS on one pixel lattice, neighbours overlapping by a pixel or two, with a `grid.geojson` plan
of every tile."""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from dira.core import evict_oldest, part_path
from dira.domain import ByUnit
from dira.raster import (
    VALID_SHARE,
    Grid,
    RasterDataset,
    block_units_from,
    dated,
    grid_for,
    slugs,
    unit_px_for,
    user_tags,
)

VIEW_UNITS = 512  # the widest view (units a side) a region read serves on a tiled grid
HANDLES = 32  # open tile files per dataset
LIST_TTL_S = 30.0  # how long a tile listing is trusted before `refresh` lists again
FETCHERS = 8


@dataclass(frozen=True)
class Tile:
    id: str
    bounds: tuple[float, float, float, float]  # left, bottom, right, top in the dataset CRS,
    # a superset of the tile's pixels when only planned
    version: str | None  # changes when the file does; None: planned, not arrived
    full: bool = True  # its planned tile is a whole grid square, not one the area clips


class TileSource(Protocol):
    def tiles(self) -> list[Tile]:
        """Every tile, planned or arrived; the list may grow between calls."""
        ...

    def fetch(self, tile_id: str) -> Path:
        """A local path to the arrived tile, downloaded first if need be; thread-safe."""
        ...


def file_version(path: Path) -> str:
    st = path.stat()
    return f"{st.st_mtime_ns}-{st.st_size}"


def planned_bounds(grid: Path, crs) -> dict[str, tuple[float, float, float, float]]:
    """A grid plan (GeoJSON of WGS84 tile polygons with an `id` property) as bounds in `crs`,
    each the envelope of its polygon."""
    from rasterio.warp import transform_bounds

    out = {}
    for f in json.loads(Path(grid).read_text())["features"]:
        xs, ys = coords(f["geometry"])
        box = (min(xs), min(ys), max(xs), max(ys))
        left, bottom, right, top = transform_bounds("EPSG:4326", crs, *box, densify_pts=21)
        out[str(f["properties"]["id"])] = (float(left), float(bottom), float(right), float(top))
    return out


def full_tiles(grid: Path) -> set[str]:
    """The ids of the plan's tiles the area of interest does not clip: those as large as the
    largest tile (all of them when every tile is clipped)."""

    def ring(r) -> float:
        x, y = np.asarray(r, dtype=np.float64).T[:2]
        return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2

    def area(geom: dict) -> float:
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        return sum(ring(p[0]) - sum(ring(h) for h in p[1:]) for p in polys)

    areas = {
        str(f["properties"]["id"]): area(f["geometry"])
        for f in json.loads(Path(grid).read_text())["features"]
    }
    top = max(areas.values(), default=0.0)
    return {tid for tid, a in areas.items() if a >= 0.99 * top}


def coords(geom: dict) -> tuple[list[float], list[float]]:
    pts: list = []

    def walk(c):
        if isinstance(c[0], (int, float)):
            pts.append(c)
        else:
            for x in c:
                walk(x)

    walk(geom["coordinates"])
    return [p[0] for p in pts], [p[1] for p in pts]


ID = "{id}"


def tiled(path: Path | str) -> bool:
    """A folder of tiles, or a tile path pattern with `{id}`."""
    return ID in str(path) or Path(path).is_dir()


class FolderTiles:
    """Tiles as GeoTIFFs at a path pattern with `{id}` (`tiles/{id}/s2.tif`), or in a folder
    (`<folder>/{id}.tif`); planned ones from a `grid.geojson` plan when given or found beside the
    folder holding the tiles or one level above it."""

    def __init__(self, root: Path | str, plan: Path | str | None = None):
        root = str(root)
        self.pattern = root if ID in root else str(Path(root) / f"{ID}.tif")
        self.head, self.tail = self.pattern.split(ID, 1)
        found = [d / "grid.geojson" for d in Path(self.head).parents[:2]]
        self.plan = Path(plan) if plan else next((f for f in found if f.exists()), None)
        self._headers: dict[str, tuple] = {}
        self._planned: dict | None = None
        self._full: set[str] | None = None

    def _bounds(self, tid: str, path: Path, version: str) -> tuple:
        hit = self._headers.get(tid)
        if hit is None or hit[0] != version:
            with rasterio.open(path) as src:
                hit = (version, tuple(float(v) for v in src.bounds), src.crs)
            self._headers[tid] = hit
        return hit[1:]

    def tiles(self) -> list[Tile]:
        out, crs = {}, None
        if self.plan is not None and self._full is None:
            self._full = full_tiles(self.plan)
        full = self._full
        for name in sorted(glob.glob(glob.escape(self.head) + "*" + glob.escape(self.tail))):
            path, tid = Path(name), name[len(self.head) : len(name) - len(self.tail)]
            v = file_version(path)
            b, crs = self._bounds(tid, path, v)
            out[tid] = Tile(tid, b, v, full is None or tid in full)
        if self.plan is not None and crs is not None:
            if self._planned is None:
                self._planned = planned_bounds(self.plan, crs)
            for tid, b in self._planned.items():
                out.setdefault(tid, Tile(tid, b, None, full is None or tid in full))
        return [out[k] for k in sorted(out)]

    def fetch(self, tile_id: str) -> Path:
        path = Path(self.pattern.replace(ID, tile_id))
        if not path.exists():
            raise FileNotFoundError(f"tile {tile_id} has not arrived at {path}")
        return path


def single_window(src) -> list[str] | None:
    """Band names of a tile with one `window` tag ("2024_m06_B02" -> "B02"), whose descriptions
    carry a time prefix the stack layout cannot split; None for anything else."""
    descs = [str(d or "") for d in src.descriptions]
    windows = {src.tags(i).get("window", "") for i in range(1, src.count + 1)}
    if len(windows) != 1 or "" in windows:
        return None
    w = next(iter(windows)) + "_"
    return slugs([d[len(w) :] for d in descs]) if all(d.startswith(w) for d in descs) else None


def pixel_boxes(bounds: np.ndarray, origin, res: float) -> np.ndarray:
    """(n, 4) boxes (row0, col0, row1, col1) in grid pixels of (n, 4) CRS bounds (left, bottom,
    right, top), snapped outward by a pixel: every pixel a tile may hold."""
    x0, y0 = origin
    b = np.asarray(bounds, dtype=np.float64).reshape(-1, 4)
    return np.stack(
        [
            np.floor((y0 - b[:, 3]) / res) - 1,
            np.floor((b[:, 0] - x0) / res) - 1,
            np.ceil((y0 - b[:, 1]) / res) + 1,
            np.ceil((b[:, 2] - x0) / res) + 1,
        ],
        axis=1,
    ).astype(np.int64)


def unit_boxes(bounds: np.ndarray, spec: dict) -> np.ndarray:
    """`pixel_boxes` in units on the grid of `spec` (a `grid_spec()`), clipped to it: the
    tiles' boxes the export, large-scale inference and the web app share."""
    px = int(spec["unit_px"])
    p = pixel_boxes(bounds, spec["origin"], float(spec["res"]))
    boxes = np.stack([p[:, 0] // px, p[:, 1] // px, -(-p[:, 2] // px), -(-p[:, 3] // px)], axis=1)
    return np.clip(boxes, 0, int(spec["side"]))


class BoxIndex:
    """(row0, col0, row1, col1) boxes binned on a square lattice of `size`, so a query meets
    only the boxes of the bins it overlaps: a million tiles answer in microseconds where a pass
    over every box takes milliseconds."""

    def __init__(self, boxes: np.ndarray, size: int | None = None):
        b = np.asarray(boxes, dtype=np.int64).reshape(-1, 4)
        self.boxes = b
        if size is None:  # about a typical box: most boxes then sit in 1 to 4 bins
            size = int(np.median(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]))) if len(b) else 1
        self.size = max(int(size), 1)
        idx, keys = self._bins(b)
        order = np.argsort(keys, kind="stable")
        self.keys, self.idx = keys[order], idx[order]

    def _bins(self, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(box index, bin key) for every bin each of the boxes `b` overlaps."""
        s = self.size
        r0, c0 = b[:, 0] // s, b[:, 1] // s
        r1, c1 = (
            (np.maximum(b[:, 2], b[:, 0] + 1) - 1) // s,
            (np.maximum(b[:, 3], b[:, 1] + 1) - 1) // s,
        )
        nr, nc = r1 - r0 + 1, c1 - c0 + 1
        n = nr * nc
        which = np.repeat(np.arange(len(b)), n)
        k = _within(n)
        rows, cols = r0[which] + k // nc[which], c0[which] + k % nc[which]
        return which, rows * (1 << 32) + cols

    def pairs(self, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(query index, box index) of every query box that overlaps a box, each pair once."""
        q = np.asarray(query, dtype=np.int64).reshape(-1, 4)
        qi, keys = self._bins(q)
        lo, hi = np.searchsorted(self.keys, keys), np.searchsorted(self.keys, keys, "right")
        n = hi - lo
        a = np.repeat(qi, n)
        b = self.idx[np.repeat(lo, n) + _within(n)]
        qb, bb = q[a], self.boxes[b]
        meet = (
            (qb[:, 0] < bb[:, 2])
            & (qb[:, 2] > bb[:, 0])
            & (qb[:, 1] < bb[:, 3])
            & (qb[:, 3] > bb[:, 1])
        )
        both = np.unique(np.stack([a[meet], b[meet]], axis=1), axis=0).reshape(-1, 2)
        return both[:, 0], both[:, 1]

    def query(self, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        """The sorted indices of the boxes overlapping one box."""
        return self.pairs(np.array([[r0, c0, r1, c1]]))[1]


def _within(n: np.ndarray) -> np.ndarray:
    """0..n[i]-1 for each i, concatenated."""
    return np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)


def holding(
    boxes: np.ndarray, blocks: np.ndarray, blocks_side: int, block_units: int
) -> np.ndarray:
    """(n,) bool: which unit boxes meet any of `blocks`."""
    br, bc = np.divmod(np.asarray(blocks, dtype=np.int64), int(blocks_side))
    bu = int(block_units)
    b = np.asarray(boxes).reshape(-1, 4)
    out = np.zeros(len(b), dtype=bool)
    if len(b) and len(br):
        q = np.stack([br * bu, bc * bu, (br + 1) * bu, (bc + 1) * bu], axis=1)
        out[BoxIndex(b).pairs(q)[1]] = True
    return out


def by_block(blocks: np.ndarray):
    """(block, positions) for each distinct value of `blocks`, from one sort."""
    order = np.argsort(blocks, kind="stable")
    uc, start = np.unique(blocks[order], return_index=True)
    return zip(uc.tolist(), np.split(order, start[1:]))


def bin_mean(arr: np.ndarray, out_px: int) -> np.ndarray:
    """(C, h, w) with NaN averaged into (C, out_px, out_px) bins; bins narrower than a pixel
    repeat it."""
    _, h, w = arr.shape
    ok = ~np.isnan(arr)
    vals = np.where(ok, arr, 0.0).astype(np.float64)
    ry = np.minimum(np.floor(np.linspace(0, h, out_px + 1)[:-1]).astype(int), h - 1)
    rx = np.minimum(np.floor(np.linspace(0, w, out_px + 1)[:-1]).astype(int), w - 1)
    s = np.add.reduceat(np.add.reduceat(vals, ry, axis=1), rx, axis=2)
    n = np.add.reduceat(np.add.reduceat(ok.astype(np.float64), ry, axis=1), rx, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan).astype(np.float32)


class TiledDataset(RasterDataset):
    """A `RasterDataset` whose pixels come from the tiles of a `TileSource`. The grid covers
    the planned tiles' union from its top-left pixel corner; `grid` (a `grid_spec()` saved
    with the run) pins it, since unit ids must never move. Band layout, nodata, qc and stretch
    come from the first arrived tile."""

    tiled = True

    def __init__(
        self,
        source: TileSource,
        unit_m: float | None = None,
        *,
        block_m: float | None = None,
        bands: Sequence[str] | None = None,
        times: Sequence[str] | None = None,
        true_color: Sequence[str] | None = None,
        description: str = "",
        stretch=None,
        cache_dir: Path | None = None,
        nodata: float | None = None,
        grid: dict | None = None,
        view: str | None = None,
    ):
        self._init_state(source)
        self.cache_dir = cache_dir
        self.refresh(force=True)
        arrived = [t for t in self._tiles if t.version is not None]
        if not arrived:
            raise ValueError("no tile has arrived yet")
        self.path = source.fetch(arrived[0].id)
        self.source = Path(getattr(source, "root", self.path.parent))
        src = self.src
        self.crs = src.crs
        self.res = float(abs(src.res[0]))
        self.dtype = src.dtypes[0]
        self.unit_px = unit_px_for(self.res, unit_m)
        self.unit_m = float(self.unit_px * self.res)
        names = self._layout(src, bands or single_window(src), times, true_color, nodata)
        view = dated(view) if view else None
        self._view_t = (
            self.times.index(view)
            if view and self.times and view in self.times
            else int(self.choose_view())
        )
        self._set_grid(grid, block_m)
        self._set_stretch(stretch)
        n_arrived = len(arrived)
        what = f"{self.n_bands} bands ({', '.join(names)})"
        if self.times:
            what += f" x {len(self.times)} time steps ({self.times[0]} to {self.times[-1]})"
        km = self.side * self.unit_m / 1000
        parts = [description.strip() or self.blurb]
        parts.append(
            f"{what}, {self.res:g} m pixels, tiles over up to {km:.0f} x {km:.0f} km "
            f"({n_arrived} of {len(self._tiles)} arrived), {self.crs}."
        )
        parts.append(f"The unit to label is a {self.unit_m:.4g} x {self.unit_m:.4g} m square.")
        self.description = " ".join(p for p in parts if p)

    def _init_state(self, source) -> None:
        self.tile_source: Any = source
        self._reset()
        self._listed = 0.0
        self.epoch = 0

    def _reset(self) -> None:
        self._src = None
        self._lock = threading.RLock()
        self._handles: OrderedDict[str, tuple] = OrderedDict()
        self._valid: OrderedDict[tuple, np.ndarray] = OrderedDict()

    # ---- the grid
    def _set_grid(self, spec: dict | None, block_m: float | None) -> None:
        if spec:
            x0, y0 = (float(v) for v in spec["origin"])
            if int(spec["unit_px"]) != self.unit_px or abs(float(spec["res"]) - self.res) > 1e-9:
                raise ValueError(f"the saved grid {spec} does not match unit_px {self.unit_px}")
            side, block_units = int(spec["side"]), int(spec["block_units"])
        else:
            left, bottom = self._boxes[:, 0].min(), self._boxes[:, 1].min()
            right, top = self._boxes[:, 2].max(), self._boxes[:, 3].max()
            x0 = math.floor(left / self.res) * self.res
            y0 = math.ceil(top / self.res) * self.res
            w = math.ceil((right - x0) / self.res)
            h = math.ceil((y0 - bottom) / self.res)
            g = grid_for(w, h, self.unit_px, block_units_from(block_m, self.unit_m))
            side, block_units = g.side, g.block_units
        self.origin = (x0, y0)
        self.transform = Affine(self.res, 0.0, x0, 0.0, -self.res, y0)
        self.unit_transform = self.transform @ Affine.scale(self.unit_px)
        self.width = self.height = side * self.unit_px
        self.bounds = (x0, y0 - self.height * self.res, x0 + self.width * self.res, y0)
        self.grid = Grid(self.unit_px, side, side // block_units, block_units, side, side)
        self.side, self.blocks_side = side, side // block_units
        self._spec = json.dumps([self.grid_spec(), type(self).__name__])
        self._index()

    def grid_spec(self) -> dict:
        return {
            "crs": self.crs.to_string(),
            "origin": [float(self.origin[0]), float(self.origin[1])],
            "res": self.res,
            "unit_px": self.unit_px,
            "side": int(self.side),
            "block_units": int(self.block_units),
        }

    def refresh(self, force: bool = False) -> None:
        """List the tiles again (at most every LIST_TTL_S unless forced); a change in what has
        arrived bumps `epoch`, which re-keys every cache that depends on it."""
        import time

        if not force and time.monotonic() - self._listed < LIST_TTL_S:
            return
        tiles = sorted(self.tile_source.tiles(), key=lambda t: t.id)
        self._listed = time.monotonic()
        if tiles == getattr(self, "_tiles", None):
            return
        self._tiles = tiles
        self._pos = {t.id: i for i, t in enumerate(tiles)}
        self._boxes = np.array([t.bounds for t in tiles], dtype=np.float64).reshape(-1, 4)
        self._arrived = np.array([t.version is not None for t in tiles], dtype=bool)
        self.epoch += 1
        if hasattr(self, "origin"):
            self._index()

    def _index(self) -> None:
        """Every tile's pixel box on the grid, indexed: the tiles a read may need."""
        self._px = pixel_boxes(self._boxes, self.origin, self.res)
        self._core = self._px + np.array([1, 1, -1, -1])  # without pixel_boxes' margin
        self._idx = BoxIndex(self._px)
        self._tb = None  # tile_boxes, built again for these tiles

    def _hits(self, r0: int, c0: int, r1: int, c1: int, arrived: bool = True) -> np.ndarray:
        hit = self._idx.query(r0, c0, r1, c1)
        return hit[self._arrived[hit]] if arrived else hit

    def tiles_under(self, r0: int, c0: int, r1: int, c1: int) -> list[Tile]:
        """Planned and arrived tiles that may hold pixels of the pixel box."""
        return [self._tiles[i] for i in self._hits(r0, c0, r1, c1, arrived=False)]

    def block_box(self, block: int) -> tuple[int, int, int, int]:
        """(row0, col0, row1, col1) in units."""
        br, bc = divmod(int(block), int(self.blocks_side))
        bu = int(self.block_units)
        return br * bu, bc * bu, (br + 1) * bu, (bc + 1) * bu

    def _px_box(self, r0: int, c0: int, r1: int, c1: int) -> tuple[int, int, int, int]:
        px = self.unit_px
        return r0 * px, c0 * px, r1 * px, c1 * px

    # ---- reads
    @property
    def src(self):
        if self._src is None or self._src.closed:
            self._src = rasterio.open(self.path)
        return self._src

    def _open(self, tile: Tile):
        """(handle, row offset, col offset) of an arrived tile, from its own transform."""
        key = f"{tile.id}@{tile.version}"
        hit = self._handles.get(key)
        if hit is not None:
            self._handles.move_to_end(key)
            return hit
        src = rasterio.open(self.tile_source.fetch(tile.id))
        t = src.transform
        if (
            src.crs != self.crs
            or abs(abs(t.a) - self.res) > 1e-6
            or abs(abs(t.e) - self.res) > 1e-6
        ):
            src.close()
            raise ValueError(f"tile {tile.id} is not on the dataset's CRS and pixel size")
        ro, co = (self.origin[1] - t.f) / self.res, (t.c - self.origin[0]) / self.res
        if abs(ro - round(ro)) > 1e-3 or abs(co - round(co)) > 1e-3:
            src.close()
            raise ValueError(f"tile {tile.id} is off the dataset's pixel lattice")
        hit = (src, int(round(ro)), int(round(co)))
        self._handles[key] = hit
        while len(self._handles) > HANDLES:
            self._handles.popitem(last=False)[1][0].close()
        return hit

    def read_px(
        self, row0: int, col0: int, h: int, w: int, indexes: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        self.refresh()
        idx = list(indexes)
        raw = np.full((len(idx), h, w), self.fill, dtype=self.dtype)
        covered = np.zeros((h, w), dtype=bool)
        with self._lock:
            for i in self._hits(row0, col0, row0 + h, col0 + w):
                src, ro, co = self._open(self._tiles[i])
                a0, a1 = max(row0, ro), min(row0 + h, ro + src.height)
                b0, b1 = max(col0, co), min(col0 + w, co + src.width)
                if a1 <= a0 or b1 <= b0:
                    continue
                ys, xs = slice(a0 - row0, a1 - row0), slice(b0 - col0, b1 - col0)
                free = ~covered[ys, xs]
                if not free.any():
                    continue
                win = Window.from_slices((a0 - ro, a1 - ro), (b0 - co, b1 - co))
                data = src.read(idx, window=win)
                raw[:, ys, xs] = np.where(free, data, raw[:, ys, xs])
                covered[ys, xs] = True
        return raw, covered

    def resampled(
        self, r0: int, c0: int, r1: int, c1: int, out_px: int, times: Sequence[int] | None
    ) -> np.ndarray:
        if max(r1 - r0, c1 - c0) > VIEW_UNITS * self.unit_px * 1.01:
            raise ValueError(f"views on a tiled grid are at most {VIEW_UNITS} units wide")
        idx = [i for t in self._rows(times) for i in self._indexes(t)]
        raw, covered = self.read_px(r0, c0, max(r1 - r0, 1), max(c1 - c0, 1), idx)
        vals = self.planes(raw)
        vals[:, ~covered] = np.nan
        return bin_mean(vals, out_px).reshape(-1, self.n_bands, out_px, out_px)

    # ---- units and blocks, arithmetic on ids
    def block_of(self, units) -> np.ndarray:
        return self.block_offset(units)[0]

    def xy_of(self, units) -> np.ndarray:
        rows, cols = np.divmod(np.asarray(units, dtype=np.int64), int(self.side))
        T = self.unit_transform
        x = T.c + (cols + 0.5) * T.a
        y = T.f + (rows + 0.5) * T.e
        return np.stack([x, y], axis=-1).astype(np.float32)

    @property
    def unit_block(self):  # type: ignore[override]
        return ByUnit(self.block_of)

    @property
    def unit_xy(self):  # type: ignore[override]
        return ByUnit(self.xy_of)

    @property
    def valid(self):  # type: ignore[override]
        return ByUnit(self.valid_at)

    def block_units_of(self, block: int) -> np.ndarray:
        r0, c0, r1, c1 = self.block_box(block)
        rows, cols = np.arange(r0, r1, dtype=np.int64), np.arange(c0, c1, dtype=np.int64)
        return (rows[:, None] * int(self.side) + cols[None, :]).ravel()

    def block_valid(self, block: int) -> np.ndarray:
        """(block_units**2,) bool: units with at least VALID_SHARE of their pixels imaged in the
        view step's first band, by the arrived tiles; a tile landing under the block may add
        more. Cached until a tile under the block changes."""
        bu = int(self.block_units)
        self.refresh()
        r0, c0, r1, c1 = self._px_box(*self.block_box(block))
        under = self._hits(r0, c0, r1, c1, arrived=False)
        key = (int(block), tuple(f"{self._tiles[i].id}@{self._tiles[i].version}" for i in under))
        hit = self._valid.get(key)
        if hit is not None:
            return hit
        if not self._arrived[under].any():
            out = np.zeros(bu * bu, dtype=bool)
        else:
            plane = self.plane_index(self._view_t, 0)
            raw, covered = self.read_px(r0, c0, r1 - r0, c1 - c0, [plane])
            ok = covered
            if self.nodata is not None and np.isfinite(self.nodata):
                ok = ok & (raw[0] != self.nodata)
            px = self.unit_px
            share = ok.reshape(bu, px, bu, px).mean(axis=(1, 3))
            out = (share >= VALID_SHARE).ravel()
        with self._lock:
            self._valid[key] = out
            while len(self._valid) > 50_000:
                self._valid.popitem(last=False)
        return out

    def block_offset(self, units) -> tuple[np.ndarray, np.ndarray]:
        """(block, position inside the block, row-major) of each unit."""
        rows, cols = np.divmod(np.asarray(units, dtype=np.int64), int(self.side))
        bu = int(self.block_units)
        return (rows // bu) * int(self.blocks_side) + cols // bu, (rows % bu) * bu + cols % bu

    def valid_at(self, units) -> np.ndarray:
        u = np.asarray(units, dtype=np.int64).ravel()
        out = np.zeros(len(u), dtype=bool)
        inside = np.flatnonzero((u >= 0) & (u < int(self.side) ** 2))
        blocks, off = self.block_offset(u[inside])
        for c, at in by_block(blocks):
            out[inside[at]] = self.block_valid(c)[off[at]]
        return out

    def units_in(self, blocks) -> np.ndarray:
        parts = [
            self.block_units_of(int(c))[self.block_valid(int(c))] for c in np.atleast_1d(blocks)
        ]
        return np.sort(np.concatenate(parts)) if parts else np.array([], dtype=np.int64)

    @property
    def valid_units(self) -> np.ndarray:  # type: ignore[override]
        raise NotImplementedError("a tiled dataset has no list of every unit; use units_in(blocks)")

    def blocks_of_tile(self, tile_id: str) -> np.ndarray:
        """Blocks whose centre lies in the tile's box: a block straddling two tiles belongs to the
        one holding its middle (or both), so neighbouring tiles leave no seam."""
        r0, c0, r1, c1 = (int(v) for v in self._core[self._pos[tile_id]])
        span = int(self.block_units) * self.unit_px
        n = int(self.blocks_side)
        rows = np.arange(max(math.ceil(r0 / span - 0.5), 0), min(math.ceil(r1 / span - 0.5), n))
        cols = np.arange(max(math.ceil(c0 / span - 0.5), 0), min(math.ceil(c1 / span - 0.5), n))
        return (rows[:, None] * n + cols[None, :]).ravel()

    def tiles_of(self, blocks) -> list[str]:
        """The arrived tiles holding the centre of any of `blocks`."""
        self.refresh()
        br, bc = np.divmod(np.unique(np.asarray(blocks, dtype=np.int64)), int(self.blocks_side))
        span = int(self.block_units) * self.unit_px
        y, x = (br + 0.5) * span, (bc + 0.5) * span
        yi, xi = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
        q, i = self._idx.pairs(np.stack([yi, xi, yi + 1, xi + 1], axis=1))
        p = self._core[i]
        hit = (y[q] >= p[:, 0]) & (y[q] < p[:, 2]) & (x[q] >= p[:, 1]) & (x[q] < p[:, 3])
        return [self._tiles[k].id for k in np.unique(i[hit & self._arrived[i]])]

    def arrived_tiles(self, full: bool = False) -> list[str]:
        """The arrived tiles; with `full`, only those the area does not clip."""
        self.refresh()
        return [t.id for t in self._tiles if t.version is not None and (t.full or not full)]

    def tiles_at(self, units) -> list[str]:
        """Arrived tiles whose `tile_boxes` hold `units`, one per unit (the first): the tiles
        whose maps cover them."""
        held = set(self.tile_of(np.unique(np.asarray(units, dtype=np.int64))))
        return [t for t in self._tile_index()[0] if t in held]

    def tile_of(self, units) -> list[str | None]:
        """Per unit, the first arrived tile whose `tile_boxes` hold it (None outside them)."""
        ids, _, index = self._tile_index()
        u = np.asarray(units, dtype=np.int64).ravel()
        rows, cols = np.divmod(u, int(self.side))
        q, i = index.pairs(np.stack([rows, cols, rows + 1, cols + 1], axis=1))
        units_at, first = np.unique(q, return_index=True)  # pairs come sorted: the lowest
        out: list[str | None] = [None] * len(u)
        for unit, k in zip(units_at, i[first]):
            out[int(unit)] = ids[int(k)]
        return out

    def signatures(self) -> dict[str, np.ndarray]:
        """Arrived tiles' signatures (their source's `signatures()`, e.g. the mean of each
        tile's embeddings); none when the source keeps none."""
        get = getattr(self.tile_source, "signatures", None)
        return get() if get is not None else {}

    def units_of_tiles(self, tiles: Sequence[str]) -> np.ndarray:
        """The valid units in the `tile_boxes` of the arrived `tiles`: a tile's map covers it
        whole, blocks straddling its edges included. Read block by block from `block_valid`."""
        ids, boxes = self.tile_boxes()
        want, side, bu, n = set(tiles), int(self.side), int(self.block_units), int(self.blocks_side)
        parts = [np.zeros(0, dtype=np.int64)]
        for tid, (r0, c0, r1, c1) in zip(ids, boxes):
            if tid not in want:
                continue
            for br in range(r0 // bu, -(-r1 // bu)):
                for bc in range(c0 // bu, -(-c1 // bu)):
                    a0, a1 = max(r0, br * bu), min(r1, (br + 1) * bu)
                    b0, b1 = max(c0, bc * bu), min(c1, (bc + 1) * bu)
                    ok = self.block_valid(br * n + bc).reshape(bu, bu)
                    rr, kk = np.nonzero(
                        ok[a0 - br * bu : a1 - br * bu, b0 - bc * bu : b1 - bc * bu]
                    )
                    parts.append((rr + a0) * side + kk + b0)
        return np.unique(np.concatenate(parts))

    def available_blocks(self, tiles: Sequence[str] | None = None) -> np.ndarray:
        """Every block whose centre lies in an arrived tile of `tiles` (all of them by default)
        and that holds a valid unit."""
        ids = set(self.arrived_tiles())
        blocks: set[int] = set()
        for tid in ids if tiles is None else ids & set(tiles):
            blocks.update(int(c) for c in self.blocks_of_tile(tid))
        return np.array([c for c in sorted(blocks) if self.block_valid(c).any()], dtype=np.int64)

    def random_blocks(
        self,
        k: int,
        rng: np.random.Generator,
        exclude=(),
        tiles: Sequence[str] | None = None,
    ) -> list[int]:
        """`k` blocks, each with a valid unit, none in `exclude`, taken in turn from the arrived
        `tiles` (all of them by default) in random order: spread over as many tiles as `k`
        allows."""
        skip = {int(c) for c in exclude}
        ids = self.arrived_tiles()
        if tiles is not None:
            keep = set(tiles)
            ids = [t for t in ids if t in keep]
        order = rng.permutation(len(ids))
        queues: list[list[int]] = []  # each tile's blocks, shuffled when its first turn comes
        out: list[int] = []
        turn = 0
        while len(out) < k and (turn == 0 or any(len(q) > turn for q in queues)):
            for j, i in enumerate(order):
                if len(out) >= k:
                    break
                if j == len(queues):
                    queues.append(rng.permutation(self.blocks_of_tile(ids[i])).tolist())
                if turn < len(queues[j]):
                    c = queues[j][turn]
                    if c not in skip and self.block_valid(c).any():
                        out.append(c)
                        skip.add(c)
            turn += 1
        return out

    def prefetch(self, blocks) -> None:
        """Fetch the tiles under `blocks` (with a unit of halo) in parallel, outside any lock."""
        ids: set[str] = set()
        for c in np.atleast_1d(blocks):
            r0, c0, r1, c1 = self._px_box(*self.block_box(int(c)))
            p = self.unit_px
            ids.update(self._tiles[i].id for i in self._hits(r0 - p, c0 - p, r1 + p, c1 + p))
        if ids:
            with ThreadPoolExecutor(min(FETCHERS, len(ids))) as ex:
                list(ex.map(self.tile_source.fetch, sorted(ids)))

    def version(self, row0: int, col0: int, rows: int, cols: int) -> str:
        """What a box of units reads: the grid and every tile under it with its version."""
        r0, c0, r1, c1 = self._px_box(row0, col0, row0 + rows, col0 + cols)
        tiles = sorted(f"{t.id}@{t.version}" for t in self.tiles_under(r0, c0, r1, c1))
        return f"{self._spec}{tiles}"

    @property
    def min_zoom(self) -> int:
        """The smallest quadtree zoom whose views are at most VIEW_UNITS wide."""
        return max(0, math.ceil(math.log2(max(int(self.side) / VIEW_UNITS, 1))))

    def tile_boxes(self) -> tuple[list[str], np.ndarray]:
        """Arrived tile ids and their (n, 4) unit boxes (row0, col0, row1, col1) from the
        listing, clipped to the grid: a tile's units without opening it."""
        ids, boxes, _ = self._tile_index()
        return ids, boxes

    def _tile_index(self) -> tuple[list[str], np.ndarray, BoxIndex]:
        """`tile_boxes` with an index over the boxes, built once per listing."""
        self.refresh()
        if self._tb is None:
            idx = np.flatnonzero(self._arrived)
            boxes = unit_boxes(self._boxes[idx], self.grid_spec())
            self._tb = ([self._tiles[i].id for i in idx], boxes, BoxIndex(boxes))
        return self._tb

    def tile_units(self, tile_id: str) -> tuple[int, int, int, int]:
        """(row0, col0, row1, col1) in units of an arrived tile's own pixels, on the grid."""
        src, ro, co = self._open(self._tiles[self._pos[tile_id]])
        px = self.unit_px
        r0, c0 = max(ro // px, 0), max(co // px, 0)
        r1 = min(-(-(ro + src.height) // px), int(self.side))
        c1 = min(-(-(co + src.width) // px), int(self.side))
        return r0, c0, r1, c1

    # ---- pickling: a bundle carries the dataset, not its files
    def __getstate__(self):  # not the tiles: `attach` lists them again
        state = self.__dict__.copy()
        tiles = ("_tiles", "_pos", "_boxes", "_arrived", "_px", "_core", "_idx", "_tb")
        for k in ("_src", "_lock", "_handles", "_valid", "tile_source", *tiles):
            state.pop(k, None)
        return state

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._reset()
        self.tile_source = None

    def attach(self, source: TileSource) -> None:
        """Read from `source` (a bundle unpickled elsewhere): the tiles listed afresh on the
        pinned grid."""
        self.tile_source = source
        self._listed = 0.0
        self.refresh(force=True)
        arrived = [t for t in self._tiles if t.version is not None]
        if arrived:
            self.path = source.fetch(arrived[0].id)

    def close(self) -> None:
        with self._lock:
            for h in self._handles.values():
                h[0].close()
            self._handles.clear()
        super().close()


_POOL: list[ThreadPoolExecutor] = []


def pool() -> ThreadPoolExecutor:
    """One thread per core this process may use, shared by every feature store."""
    if not _POOL:
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        _POOL.append(ThreadPoolExecutor(n or 1, thread_name_prefix="dira-blocks"))
    return _POOL[0]


def as_tiled(ds) -> TiledDataset:
    """`ds` as the tiled dataset it must be."""
    if not getattr(ds, "tiled", False):
        raise TypeError(f"{type(ds).__name__} is not a tiled dataset")
    return ds


class FeatureStore:
    """A tiled dataset's features, indexed like the dense (n_units, d) array: `F[units]`. Each
    block is encoded once (`encoder.encode_box`) into `root/<block>-<key>.npy`, the key hashing
    what the block read, so new or replaced tiles re-encode only the blocks they touch. With
    `max_bytes`, the block files read longest ago go once the folder outgrows it (to 90%)."""

    def __init__(self, ds, encoder, root: Path, cache: int = 64, max_bytes: int = 0):
        ds = as_tiled(ds)
        if not hasattr(encoder, "encode_box"):
            raise TypeError(
                f"{type(encoder).__name__} has no encode_box: a tiled dataset needs an encoder "
                "that encodes a box of units (dira.PixelStatsEncoder, dira.StackEncoder)"
            )
        self.ds, self.encoder, self.root = ds, encoder, Path(root)
        self._open: OrderedDict[str, np.ndarray] = OrderedDict()
        self._keys: dict[tuple[int, int], str] = {}
        self._cache = cache
        self._lock = threading.Lock()
        self.max_bytes = max_bytes
        self._bytes: int | None = None  # the folder's size, counted at a capped store's first write
        self._trimming = threading.Lock()

    def path(self, block: int) -> Path:
        key = (int(block), self.ds.epoch)
        name = self._keys.get(key)
        if name is None:
            r0, c0, r1, c1 = self.ds.block_box(block)
            v = self.encoder.version(r0, c0, r1 - r0, c1 - c0)
            h = hashlib.sha1(v.encode(), usedforsecurity=False).hexdigest()[:16]
            name = self._keys[key] = f"{int(block)}-{h}.npy"
        return self.root / name

    def block(self, block: int) -> np.ndarray:
        path = self.path(block)
        with self._lock:
            hit = self._open.get(str(path))
            if hit is not None:
                self._open.move_to_end(str(path))
                return hit
        try:
            X = np.load(path)  # whole: a memory map opens slower than a block file reads
            if self.max_bytes:
                with suppress(OSError):
                    os.utime(path)  # read now: the trim drops the blocks read longest ago
        except FileNotFoundError:  # never encoded, or trimmed
            r0, c0, r1, c1 = self.ds.block_box(block)
            X = np.asarray(self.encoder.encode_box(r0, c0, r1 - r0, c1 - c0), dtype=np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = part_path(path)
            np.save(tmp, X)
            os.replace(tmp, path)
            if self.max_bytes:
                self._wrote(path.stat().st_size)
        with self._lock:
            self._open[str(path)] = X
            while len(self._open) > self._cache:
                self._open.popitem(last=False)
        return X

    def _wrote(self, size: int) -> None:
        with self._lock:
            if self._bytes is not None:
                self._bytes += size
            due = self._bytes is None or self._bytes > self.max_bytes
        if due and self._trimming.acquire(blocking=False):  # one trim at a time
            try:
                first = self._bytes is None
                self._bytes = self.trim(self.max_bytes if first else int(self.max_bytes * 0.9))
            finally:
                self._trimming.release()

    def trim(self, max_bytes: int) -> int:
        """Delete the block files read longest ago until the folder holds at most `max_bytes`;
        returns the bytes left. A deleted block encodes again the next time it is read."""
        files = []
        try:
            with os.scandir(self.root) as it:
                for e in it:
                    if e.name.endswith(".npy") and e.is_file():
                        st = e.stat()
                        files.append((st.st_mtime, st.st_size, e.path))
        except FileNotFoundError:
            return 0
        return evict_oldest(files, max_bytes)

    def ensure(self, blocks) -> None:
        """Fetch the tiles the blocks not yet encoded read, side by side; they encode when read."""
        missing = [int(c) for c in np.atleast_1d(blocks) if not self.path(int(c)).exists()]
        if missing:
            self.ds.prefetch(missing)

    def __getitem__(self, units):
        u = np.asarray(units, dtype=np.int64)
        blocks, off = self.ds.block_offset(u.ravel())
        out = None
        groups = list(by_block(blocks))
        if len(groups) > 1 and getattr(self.encoder, "concurrent", False):
            for c, _ in groups:  # keys first, here: they read the tile listing
                self.path(c)
            loaded = pool().map(self.block, [c for c, _ in groups])  # side by side, in order
        else:
            loaded = (self.block(c) for c, _ in groups)
        for (c, at), X in zip(groups, loaded):
            if out is None:
                out = np.empty((len(blocks), X.shape[1]), dtype=np.float32)
            out[at] = X[off[at]]
        if out is None:
            return np.zeros((0, 0), dtype=np.float32)
        return out[0] if u.ndim == 0 else out.reshape(u.shape + (out.shape[1],))


def inspect(root: Path | str, unit_m: float | None = None, block_m: float | None = None) -> dict:
    """What `raster.inspect` says of one GeoTIFF, for a folder of tiles."""
    source = FolderTiles(root)
    tiles = source.tiles()
    arrived = [t for t in tiles if t.version is not None]
    out: dict = {"path": str(root), "exists": bool(arrived), "tiled": True}
    if not arrived:
        return out
    ds = TiledDataset(source, unit_m, block_m=block_m)
    tags = {k: v[:200] for k, v in user_tags(ds.src).items()}
    stack = (
        {"times": ds.times, "bands": list(ds.bands), "n_times": len(ds.times)} if ds.times else None
    )
    from rasterio.warp import transform_bounds

    left, bottom = ds.origin[0], ds.origin[1] - ds.side * ds.unit_m
    right, top = ds.origin[0] + ds.side * ds.unit_m, ds.origin[1]
    out |= {
        "n_tiles": len(tiles),
        "n_arrived": len(arrived),
        "crs": ds.crs.to_string(),
        "res_m": ds.res,
        "bands": list(ds.bands),
        "tags": tags,
        "stack": stack,
        "bounds_wgs84": [
            round(v, 5) for v in transform_bounds(ds.crs, "EPSG:4326", left, bottom, right, top)
        ],
        "suggest": {
            "tiled": True,
            "unit_m": ds.unit_m,
            "unit_px": ds.unit_px,
            "unit_source": "pixel" if unit_m is None else "given",
            "side": int(ds.side),
            "n_units": int(ds.side) ** 2,
            "block_m": ds.block_units * ds.unit_m,
            "block_units": int(ds.block_units),
            "block_source": "auto" if block_m is None else "given",
            "n_blocks": int(ds.n_blocks),
            "grid": ds.grid_spec(),
        },
    }
    ds.close()
    return out


def sources_of(encoder) -> list:
    """The datasets an encoder reads, a stack's in order."""
    parts = getattr(encoder, "encoders", None)
    if parts is not None:
        return [d for e in parts for d in sources_of(e)]
    ds = getattr(encoder, "ds", None)
    return [] if ds is None else [ds]
