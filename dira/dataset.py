# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `Dataset` contract: declare the bands, implement one read at a WGS84 point.

Every dataset reads a square around a longitude and latitude, so datasets need not share a grid:
a basemap, another period or another region read the same way. The pipeline's own imagery (the
first dataset) also says where the map lies: its `crs` and `bounds`. DIRA lays the map's grid
over the bounds from there: units of `unit_m` meters, grouped in cells about `cell_m` wide,
padded to a square; a unit's id is `row * side + col`, row 0 at the top. Which units hold
imagery, unit cells, centres and WGS84 positions derive here once. `dira.read` turns the
declarations into the one `read` MCP tool the sub-agents call; the agent picks a dataset by name.
"""

from __future__ import annotations

import calendar
import math
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import date, timedelta
from functools import cached_property
from typing import Any

import numpy as np

IO_LOCK = threading.Lock()  # around every dataset read from the unit server's threads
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
    cell_m: float | None = None  # blocks cross-validation holds out; None: about a quarter
    tiled: bool = False  # True: read from tiles (`dira.tiles`); no array over every unit exists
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

    # ---- the grid DIRA maps on, from `crs`, `bounds`, `unit_m` and `cell_m`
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
        """(side, cells_side): `grid_shape()` padded to a square of whole cells."""
        from dira.raster import cell_units_from, grid_for

        rows, cols = self.grid_shape()
        g = grid_for(cols, rows, 1, cell_units_from(self.cell_m, float(self.unit_m)))
        return g.side, g.cells_side

    @cached_property
    def side(self) -> int:
        """Units per side of the square grid."""
        return self._layout[0]

    @cached_property
    def cells_side(self) -> int:
        """Cells per side of the square grid."""
        return self._layout[1]

    @cached_property
    def unit_transform(self) -> Any:
        """Affine of the unit grid, one pixel per unit, from the top-left of `bounds`."""
        if self.bounds is None:
            return None
        from rasterio.transform import from_origin

        u = float(self.unit_m)
        return from_origin(float(self.bounds[0]), float(self.bounds[3]), u, u)

    @cached_property
    def valid(self) -> np.ndarray | None:
        """(n_units,) bool: units where any time step of the first band holds data, from one
        low-resolution read per cell; None when every unit does."""
        cu, n_side, side = int(self.cell_units), int(self.cells_side), int(self.side)
        first = [next(iter(self.bands))]
        out = np.zeros(self.n_units, dtype=bool)
        for cell in range(self.n_cells):
            cr, cc = divmod(cell, n_side)
            lon, lat = self.point((cr + 0.5) * cu, (cc + 0.5) * cu)
            with IO_LOCK:
                arr = np.asarray(self.read(lon, lat, cu * float(self.unit_m), first, None, cu))
            if arr.shape[-2:] != (cu, cu):
                raise ValueError(
                    f"{self.name}.read(px={cu}) returned {arr.shape}, expected {cu} x {cu}"
                )
            rows = np.arange(cr * cu, (cr + 1) * cu)[:, None]
            cols = np.arange(cc * cu, (cc + 1) * cu)[None, :]
            out[(rows * side + cols).ravel()] = np.isfinite(arr).any(axis=(0, 1)).ravel()
        return None if out.all() else out

    # ---- derived from the declaration
    @property
    def n_units(self) -> int:
        return int(self.side) * int(self.side)

    @property
    def n_cells(self) -> int:
        return int(self.cells_side) * int(self.cells_side)

    @property
    def cell_units(self) -> int:
        return int(self.side) // int(self.cells_side)

    @cached_property
    def unit_cell(self) -> np.ndarray:
        """(n_units,) cell id of every unit."""
        rows, cols = np.divmod(np.arange(self.n_units), int(self.side))
        return ((rows // self.cell_units) * int(self.cells_side) + cols // self.cell_units).astype(
            int
        )

    @cached_property
    def unit_xy(self) -> np.ndarray | None:
        """(n_units, 2) float32 unit centres in `crs` units; None when not georeferenced."""
        if self.unit_transform is None:
            return None
        from rasterio.transform import xy

        rows, cols = np.divmod(np.arange(self.n_units), int(self.side))
        x, y = xy(self.unit_transform, rows, cols)
        return np.stack([x, y], axis=1).astype(np.float32)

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

    def units_in(self, cells) -> np.ndarray:
        """The valid units of `cells`."""
        m = np.isin(self.unit_cell, np.asarray(cells, dtype=int))
        if self.valid is not None:
            m &= self.valid
        return np.flatnonzero(m)
