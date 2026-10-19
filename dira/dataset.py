# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `Dataset` contract: declare the bands, implement one read at a WGS84 point.

Every dataset reads a square around a longitude and latitude, so datasets need not share a grid:
a basemap, another period or another region read the same way. The pipeline's own imagery (the
first dataset) also says where the map lies: its `crs` and `bounds`. DIRA lays the map's grid
over the bounds from there: units of `unit_m` meters, grouped in tiles about `tile_m` wide,
padded to a square; a unit's id is `row * side + col`, row 0 at the top, and a tile's id is
`r{row}c{col}`. Which units hold imagery, unit tiles, centres and WGS84 positions derive here
once. `dira.read` turns the
declarations into the one `read` MCP tool the sub-agents call; the agent picks a dataset by name.
"""

from __future__ import annotations

import calendar
import math
import re
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from datetime import date, timedelta
from functools import cached_property
from typing import Any

import numpy as np

# around every dataset read from the unit server's threads; reentrant, so a dataset's own `read`
# may take it as well (GDAL handles are not thread-safe)
IO_LOCK = threading.RLock()
MASKS = 256  # tiles whose imagery masks a tiled dataset keeps
TILE_ID = re.compile(r"^r(\d+)c(\d+)$")  # a tile of one image: r{row}c{col}
SOW_KEY = re.compile(r"^(\d{4})_(bw|m|d)(\d{2,3})$")  # sow's windows: YYYY_bwNN, _mMM, _dDDD
# sow's 24 biweekly windows, as days of the year (sow/plan.py BIWEEKS_DOY)
SOW_BIWEEKS = (
    (1, 15), (16, 31), (32, 46), (47, 59), (60, 74), (75, 90), (91, 105), (106, 120),
    (121, 135), (136, 151), (152, 166), (167, 181), (182, 196), (197, 212), (213, 227),
    (228, 243), (244, 258), (259, 273), (274, 288), (289, 304), (305, 319), (320, 334),
    (335, 349), (350, 366),
)  # fmt: skip
DATES = 'an ISO date ("2025-07-16") or an ISO interval of dates ("2025-07-16/2025-07-31")'


def span(label: str) -> tuple[date, date]:
    """The first and last day of a time label: an ISO date or an ISO interval of dates."""
    a, _, b = str(label).strip().partition("/")
    try:
        first, last = date.fromisoformat(a), date.fromisoformat(b or a)
    except ValueError:
        raise ValueError(f"{label!r} is not a date: give {DATES}") from None
    if last < first:
        raise ValueError(f"{label!r} ends before it starts")
    return first, last


def iso_time(label: str) -> str:
    """A time label as DIRA states it to agents: an ISO date or interval as it is; a window key
    of sow (biweekly `YYYY_bwNN`, monthly `YYYY_mMM`, daily `YYYY_dDDD`) as its dates; a
    ValueError for anything else."""
    m = SOW_KEY.match(str(label).strip())
    if not m:
        span(label)
        return str(label).strip()
    year, kind, n = int(m.group(1)), m.group(2), int(m.group(3))
    days = 366 if calendar.isleap(year) else 365

    def day(doy: int) -> date:
        return date(year, 1, 1) + timedelta(days=min(doy, days) - 1)

    if kind == "m" and 1 <= n <= 12:
        return f"{date(year, n, 1)}/{date(year, n, calendar.monthrange(year, n)[1])}"
    if kind == "bw" and n < len(SOW_BIWEEKS):
        return f"{day(SOW_BIWEEKS[n][0])}/{day(SOW_BIWEEKS[n][1])}"
    if kind == "d" and 1 <= n <= days:
        return str(day(n))
    raise ValueError(f"{label!r} names no window of sow")


class Dataset(ABC):
    """
    A dataset declares the imagery and reads it around a WGS84 point, so datasets need not share a
    grid: a basemap, another period or another region read the same way. Every point is longitude
    first.

    Every dataset declares these attributes:

    - `description`: the first sentence agents read about the imagery.
    - `bands: dict[str, str]`: band names and their descriptions, in the order `read` returns them.
    - `unit_m: float`: the side of the square a read at a unit covers, in meters. For the
      pipeline's own imagery it is also the map's pixel.

    The pipeline's own imagery (the first dataset) also says where the map lies:

    - `crs`: the coordinate reference system the map is written in.
    - `bounds: (west, south, east, north)`: the area to map, in `crs` units.

    Optional, with defaults: `name` (the `dataset` a read call names; the lower-case class name),
    `times: list[str] | None` (the time axis, each an ISO date `"2025-07-16"` or an ISO interval
    `"2025-07-16/2025-07-31"` for a composite; when set, the `read` tool gains `period`, which takes
    dates and ranges of dates, and `stat`, and tables and images show every date unless the agent
    picks some),
    `true_color: tuple[str, str, str] | None` (bands of the default image; `None` shows the first
    band in grayscale), `stretch: (lo, hi) | None` (the fixed display range of true color; `None`
    stretches each image to its 2..98 percentiles), `tile_m: float` (the width of the tiles
    cross-validation holds out whole; at most 32 units by default), and `site_only: bool`
    (`True`: labelers read it only at their own site, e.g. a label map of another year).

    Implement one method:

    - `read(lon, lat, width_m, bands=None, times=None, px=None) -> (T, len(bands), H, W) float32`: a
      square centered on the WGS84 point, `width_m` meters across, NaN where data is missing.
      `bands` names the bands to return, in that order (`None`: every band). `times` holds 0-based
      indices into `times` (`None`: every step; static data returns `T = 1`). `px` is the pixels
      per side of the result (`None`: the native resolution); the judge's views and the explore
      views ask for wide squares at `px` = 448, so serve them from overviews. A read at
      `center(unit)`, `unit_m` wide, must cover exactly that unit: the place the encoder's row for
      the unit describes.

    DIRA does the rest. It evaluates formulas such as NDVI, asking `read` only for the bands they
    use. It lays the map's grid of `unit_m` units over `bounds` (`grid_shape() -> (rows, cols)`),
    padded to a square of `side` units: a unit's id is `row * side + col` from the top-left,
    `n_units` is `side * side`, and `center(unit)` is its WGS84 point. A dataset can add methods of
    its own; DIRA does not call them.

    ```python
    import math

    import numpy as np
    from rasterio.warp import transform
    from dira import Dataset


    class Noise(Dataset):
        description = "Synthetic three-band noise, 10 m units, UTM zone 18N."
        bands = {"r": "red", "g": "green", "b": "blue"}
        unit_m = 10.0
        true_color = ("r", "g", "b")
        crs = "EPSG:32618"
        bounds = (400000.0, 4299360.0, 400640.0, 4300000.0)

        def __init__(self):
            self.img = np.random.default_rng(0).random((3, 64, 64), dtype=np.float32)

        def read(self, lon, lat, width_m, bands=None, times=None, px=None):
            (x,), (y,) = transform("EPSG:4326", self.crs, [lon], [lat])
            west, _, _, north = self.bounds
            n = max(1, round(width_m / self.unit_m))  # pixels across
            col0 = math.floor((x - west) / self.unit_m - n / 2 + 0.5)
            row0 = math.floor((north - y) / self.unit_m - n / 2 + 0.5)
            img = self.img[[list(self.bands).index(b) for b in bands or self.bands]]
            out = np.full((len(img), n, n), np.nan, np.float32)
            r = slice(max(row0, 0), min(row0 + n, 64))
            c = slice(max(col0, 0), min(col0 + n, 64))
            out[:, r.start - row0 : r.stop - row0, c.start - col0 : c.stop - col0] = img[:, r, c]
            if px:  # nearest neighbour to px x px
                i = np.arange(px) * n // px
                out = out[:, i][:, :, i]
            return out[None]
    ```

    Hold `dira.IO_LOCK` during each read of a raster file. MCP tool calls run on threads, and GDAL
    handles are not thread-safe.
    """

    # ---- declare
    description: str  # one sentence the agent reads first: sensor, period, resolution, place
    bands: dict[str, str]  # band name -> short description, in the order `read` returns them
    unit_m: float  # side of the square the agent labels, averaged for numbers, outlined in red
    name: str  # the `dataset` a read call may name; the first class's lower-case name unless set
    times: list[str] | None = None  # the time axis, each an ISO date or interval; None: static
    true_color: tuple[str, str, str] | None = None  # bands of the default image; None: first band
    stretch: tuple | None = None  # (lo, hi) of the true-color image; None: 2..98 percentiles
    # ---- the pipeline's own imagery says where the map lies; other datasets need not
    crs: Any = None  # the CRS the map is written in
    bounds: tuple[float, float, float, float] | None = None  # west, south, east, north in `crs`
    tile_m: float | None = None  # tile width; cross-validation holds out whole tiles; None: auto
    tiled: bool = False  # True: the area is too large for one array; the loop maps whole tiles
    min_zoom: int = 0  # the widest quadtree view a tiled read serves
    site_only: bool = False  # True: `read` serves it at the labeler's own site only

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if not hasattr(cls, "name"):  # a subclass of a named dataset keeps that name
            cls.name = cls.__name__.lower()

    # ---- implement
    @abstractmethod
    def read(
        self,
        lon: float,
        lat: float,
        width_m: float,
        bands: Sequence[str] | None = None,
        times: Sequence[int] | None = None,
        px: int | None = None,
    ) -> np.ndarray:
        """(T, len(bands), H, W) float32: a square `width_m` across, centered on the WGS84
        point, NaN where there is no data. `bands` names the bands to return, in that order (None:
        every band, in `bands` order); `times` are indices into `times` (None: every step; static
        data returns T = 1); `px` is the pixels per side (None: the native resolution)."""

    # ---- the grid DIRA maps on, from `crs`, `bounds`, `unit_m` and `tile_m`
    def grid_shape(self) -> tuple[int, int]:
        """(rows, cols) of units that cover `bounds`, from the top-left; the rest is padding."""
        if self.bounds is None:
            raise ValueError(
                f"{self.name} declares no bounds: the map's dataset needs crs and bounds"
            )
        west, south, east, north = (float(v) for v in self.bounds)
        u = float(self.unit_m)
        return max(1, math.ceil((north - south) / u - 1e-9)), max(
            1, math.ceil((east - west) / u - 1e-9)
        )

    @cached_property
    def _layout(self) -> tuple[int, int]:
        """(side, tiles_side): `grid_shape()` padded to a square of whole tiles."""
        from dira.grid import grid_for, tile_units_from

        rows, cols = self.grid_shape()
        g = grid_for(cols, rows, 1, tile_units_from(self.tile_m, float(self.unit_m)))
        return g.side, g.tiles_side

    @cached_property
    def side(self) -> int:
        """Units per side of the square grid."""
        return self._layout[0]

    @cached_property
    def tiles_side(self) -> int:
        """Tiles per side of the square grid."""
        return self._layout[1]

    @cached_property
    def unit_transform(self) -> Any:
        """Affine of the unit grid, one pixel per unit, from the top-left of `bounds`."""
        if self.bounds is None:
            return None
        from rasterio.transform import from_origin

        u = float(self.unit_m)
        return from_origin(float(self.bounds[0]), float(self.bounds[3]), u, u)

    def tile_mask(self, tile: str) -> np.ndarray:
        """(rows, cols) bool over the tile's box: units where any time step of the first band
        holds data, from one low-resolution read; kept until `epoch` changes."""
        cache = self.__dict__.setdefault("_tile_masks", OrderedDict())
        hit = cache.get(tile)
        if hit is not None and hit[0] == self.epoch:
            cache.move_to_end(tile)
            return hit[1]
        r0, c0, r1, c1 = self.tile_box(tile)
        h, w = r1 - r0, c1 - c0
        n = max(h, w)  # one square read from the box's top-left corner; a clipped box is less
        lon, lat = self.point(r0 + n / 2, c0 + n / 2)
        first = [next(iter(self.bands))]
        with IO_LOCK:
            arr = np.asarray(self.read(lon, lat, n * float(self.unit_m), first, None, n))
        if arr.shape[-2:] != (n, n):
            raise ValueError(f"{self.name}.read(px={n}) returned {arr.shape}, expected {n} x {n}")
        mask = np.isfinite(arr).any(axis=(0, 1))[:h, :w]
        cache[tile] = (self.epoch, mask)
        while len(cache) > MASKS:
            cache.popitem(last=False)
        return mask

    @cached_property
    def valid(self) -> Any:
        """(n_units,) bool: units where any time step of the first band holds data, from one
        low-resolution read per tile; None when every unit does. On a tiled dataset a lookup,
        `valid[units]`, that reads tile by tile: no array over every unit."""
        if self.tiled:
            from dira.domain import ByUnit

            return ByUnit(self.valid_at)
        side = int(self.side)
        out = np.zeros(self.n_units, dtype=bool)
        for t in Dataset.tile_ids(self):
            r0, c0, r1, c1 = self.tile_box(t)
            rows = np.arange(r0, r1)[:, None]
            cols = np.arange(c0, c1)[None, :]
            out[(rows * side + cols).ravel()] = self.tile_mask(t).ravel()
        self.__dict__.pop("_tile_masks", None)  # the array holds them now
        return None if out.all() else out

    # ---- derived from the declaration
    @property
    def n_units(self) -> int:
        return int(self.side) * int(self.side)

    @property
    def n_tiles(self) -> int:
        return int(self.tiles_side) * int(self.tiles_side)

    @property
    def tile_units(self) -> int:
        return int(self.side) // int(self.tiles_side)

    def tile_ids(self) -> list[str]:
        """The tiles that can be read now, row by row: by default every tile of the grid."""
        n = int(self.tiles_side)
        return [f"r{r}c{c}" for r in range(n) for c in range(n)]

    def tile_index(self, units) -> np.ndarray:
        """(n,) the position in `tile_ids()` of each unit's tile; -1 off them."""
        rows, cols = np.divmod(np.asarray(units, dtype=np.int64).ravel(), int(self.side))
        return self._tile_table()[2][self._grid_tile(rows, cols)]

    def tile_lookup(self, units) -> tuple[list[str], np.ndarray, np.ndarray]:
        """`tile_boxes()` and `tile_index(units)` from one listing: a tile arriving between two
        separate calls would shift every position after it."""
        while True:
            ids, boxes = self.tile_boxes()
            epoch = self.epoch
            at = self.tile_index(units)
            if self.epoch == epoch:
                return ids, boxes, at

    def tile_of(self, units) -> np.ndarray:
        """(n,) the id of each unit's tile; None off the tiles (`tile_index` -1)."""
        ids, _, at = self.tile_lookup(units)
        return np.array([*ids, None], dtype=object)[at]

    def random_tiles(
        self, k: int, rng: np.random.Generator, exclude=(), tiles: Sequence[str] | None = None
    ) -> list[str]:
        """`k` tiles (of `tiles`, if given) in a random order, none in `exclude`, each with a
        valid unit."""
        skip = set(exclude)
        ids = [t for t in (self.tile_ids() if tiles is None else tiles) if t not in skip]
        if not self.tiled:
            ids = [t for t in ids if len(self.units_of_tiles([t]))]
            return [str(t) for t in rng.permutation(ids)[:k]]
        out: list[str] = []  # a tiled grid reads a tile only until k are found
        for i in rng.permutation(len(ids)):
            if len(out) >= k:
                break
            if len(self.units_of_tiles([ids[i]])):
                out.append(str(ids[i]))
        return out

    def prefetch(self, tiles) -> None:
        """Fetch `tiles` before their pixels are read; a local dataset has nothing to fetch."""

    # ---- a tiled dataset (`tiled = True`) whose tiles arrive over time overrides `tile_ids`
    # and these; the defaults fit a grid whose every tile is there from the start
    epoch: int = 0  # changes whenever the set of arrived tiles does: it re-keys feature caches

    def refresh(self, force: bool = False) -> None:
        """List the tiles again; a change in what has arrived bumps `epoch`."""

    def full_tiles(self) -> list[str]:
        """The tiles of `tile_ids()` the area does not clip, which the first iteration maps."""
        return self.tile_ids()

    def tile_boxes(self) -> tuple[list[str], np.ndarray]:
        """`tile_ids()` and their (n, 4) unit boxes (row0, col0, row1, col1)."""
        ids, boxes, _ = self._tile_table()
        return ids, boxes

    def _grid_tile(self, rows, cols) -> np.ndarray:
        """The position, row by row on the grid, of the tile holding each unit."""
        tu = int(self.tile_units)
        return (rows // tu) * int(self.tiles_side) + cols // tu

    def _tile_table(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        """`tile_boxes()` and, per grid tile, its position in them (-1: not there); kept until
        `epoch` changes."""
        cached = self.__dict__.get("_tile_table_at")
        if cached is None or cached[0] != self.epoch:
            ids = self.tile_ids()
            boxes = np.array([self.tile_box(t) for t in ids], dtype=np.int64).reshape(-1, 4)
            pos = np.full(int(self.tiles_side) ** 2, -1, dtype=np.int64)
            pos[self._grid_tile(boxes[:, 0], boxes[:, 1])] = np.arange(len(ids))
            cached = self._tile_table_at = (self.epoch, ids, boxes, pos)
        return cached[1], cached[2], cached[3]

    def own_box(self, tile_id: str) -> tuple[int, int, int, int]:
        """(row0, col0, row1, col1) of the units a tile's own map covers."""
        return self.tile_box(tile_id)

    def valid_at(self, units) -> np.ndarray:
        """(n,) bool: whether each unit holds imagery; off the arrived tiles, False."""
        u = np.asarray(units, dtype=np.int64).ravel()
        if not self.tiled:
            return np.ones(len(u), dtype=bool) if self.valid is None else self.valid[u]
        out = np.zeros(len(u), dtype=bool)
        ids, _, at = self.tile_lookup(u)
        rows, cols = np.divmod(u, int(self.side))
        for j in np.unique(at[at >= 0]):
            sel = at == j
            r0, c0, _, _ = self.tile_box(ids[j])
            out[sel] = self.tile_mask(ids[j])[rows[sel] - r0, cols[sel] - c0]
        return out

    def version(self, row0: int, col0: int, rows: int, cols: int) -> str:
        """What a box of units reads; it changes whenever the pixels under the box do. Feature
        caches key on it."""
        if self.tiled:
            raise NotImplementedError(
                f"{type(self).__name__} is tiled: implement version(row0, col0, rows, cols), what "
                "a box of units reads, so cached features follow the pixels"
            )
        return f"{self.name}|{self.side}|{self.unit_m}"

    def grid_spec(self) -> dict:
        """What pins the grid of a tiled dataset across runs, saved as `[project] grid`."""
        return {}

    def class_counts(self, units, map_class, tiles: Sequence[str], k: int) -> dict:
        """Each of `tiles`' units per class (k of them) in a map over `units` (-1: none)."""
        u, mc = np.asarray(units, dtype=np.int64), np.asarray(map_class, dtype=np.int64)
        ids, _, at = self.tile_lookup(u)
        ok = (mc >= 0) & (at >= 0)
        counts = np.bincount(at[ok] * k + mc[ok], minlength=len(ids) * k).reshape(-1, k)
        want = set(tiles)
        return {t: row.tolist() for t, row in zip(ids, counts) if t in want and row.any()}

    def attach(self, source) -> None:
        """Read from `source` after unpickling elsewhere, for large-scale inference."""

    def tile_box(self, tile: str) -> tuple[int, int, int, int]:
        """(row0, col0, row1, col1) in units of the tile `r{row}c{col}`."""
        m = TILE_ID.match(str(tile))
        n, tu = int(self.tiles_side), int(self.tile_units)
        if m is None or not (int(m[1]) < n and int(m[2]) < n):
            raise ValueError(f"{tile!r} is not a tile of the {n} x {n} grid (r{{row}}c{{col}})")
        r, c = int(m[1]), int(m[2])
        return r * tu, c * tu, (r + 1) * tu, (c + 1) * tu

    def xy_of(self, units) -> np.ndarray:
        """(n, 2) float32 centres of `units` in `crs` units."""
        rows, cols = np.divmod(np.asarray(units, dtype=np.int64).ravel(), int(self.side))
        west, _, _, north = self.bounds or (0.0, 0.0, 0.0, 0.0)
        u = float(self.unit_m)
        return np.stack([west + (cols + 0.5) * u, north - (rows + 0.5) * u], 1).astype(np.float32)

    @cached_property
    def unit_xy(self) -> Any:
        """(n_units, 2) float32 unit centres in `crs` units; None when not georeferenced. On a
        tiled dataset a lookup, `unit_xy[units]`: no array over every unit."""
        if self.unit_transform is None:
            return None
        if self.tiled:
            from dira.domain import ByUnit

            return ByUnit(self.xy_of)
        return self.xy_of(np.arange(self.n_units))

    def point(self, row: float, col: float) -> tuple[float, float]:
        """WGS84 (lon, lat) of a point of the grid in units, (0, 0) its top-left corner."""
        from rasterio.warp import transform

        x, y = self.unit_transform * (float(col), float(row))
        (lon,), (lat,) = transform(self.crs, "EPSG:4326", [float(x)], [float(y)])
        return float(lon), float(lat)

    def lonlat(self, unit: int) -> tuple[float, float] | None:
        """WGS84 center of the unit, for the location line; None when not georeferenced."""
        if self.crs is None or self.unit_transform is None:
            return None
        row, col = divmod(int(unit), int(self.side))
        return self.point(row + 0.5, col + 0.5)

    def center(self, unit: int) -> tuple[float, float]:
        """WGS84 center (lon, lat) of the unit: the point a read at the unit goes to."""
        ll = self.lonlat(unit)
        if ll is None:
            raise ValueError(f"{self.name} is not georeferenced: set crs and unit_transform")
        return ll

    @property
    def valid_units(self) -> np.ndarray:
        """Every unit with imagery, in id order."""
        return np.arange(self.n_units) if self.valid is None else np.flatnonzero(self.valid)

    def units_of_tiles(self, tiles) -> np.ndarray:
        """The valid units of `tiles`, sorted."""
        side = int(self.side)
        parts = [np.zeros(0, dtype=np.int64)]
        arrived = set(self.tile_ids()) if self.tiled else None
        for t in tiles:
            if arrived is not None and t not in arrived:
                continue
            r0, c0, r1, c1 = self.tile_box(t)
            rows, cols = np.arange(r0, r1, dtype=np.int64), np.arange(c0, c1, dtype=np.int64)
            box = (rows[:, None] * side + cols[None, :]).ravel()
            parts.append(box[self.tile_mask(t).ravel()] if self.tiled else box)
        units = np.unique(np.concatenate(parts))
        return units if self.tiled or self.valid is None else units[self.valid[units]]
