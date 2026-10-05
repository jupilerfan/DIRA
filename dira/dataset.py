# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `Dataset` contract: declare the bands, implement one read at a WGS84 point.

Every dataset reads a square around a longitude and latitude, so datasets need not share a grid:
a basemap, another period or another region read the same way. The pipeline's own imagery (the
first dataset) also declares the map's grid: `side` x `side` units of `unit_m` meters, grouped in
`cells_side` x `cells_side` square cells; a unit's id is `row * side + col`, row 0 at the top. It
declares where the grid sits (`crs`, `unit_transform`) and reads `region`s from it; unit cells,
centres and WGS84 positions derive here once. `dira.read` turns the declarations into the one
`read` MCP tool the sub-agents call; the agent picks a dataset with `type`.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import numpy as np

IO_LOCK = threading.Lock()  # around every dataset read from the unit server's threads


class Dataset(ABC):
    # ---- declare
    description: str  # one sentence the agent reads first: sensor, period, resolution, place
    bands: dict[str, str]  # band name -> short description, in the order `window` returns them
    unit_m: float  # side of the square the agent labels, averaged for numbers, outlined in red
    name: str  # the `type` a read call may name; the first class's lower-case name unless set
    times: list[str] | None = None  # labels of the time axis; None for static data
    true_color: tuple[str, str, str] | None = None  # bands of the default image; None: first band
    stretch: tuple | None = None  # (lo, hi) of the true-color image; None: 2..98 percentiles
    # ---- the pipeline's own imagery declares the map's grid; other datasets need not
    side: int  # units per side of the square grid
    cells_side: int  # cells per side; `side` is a multiple of it
    valid: np.ndarray | None = None  # (n_units,) bool: units with imagery, the only ones the loop
    # samples, maps or scores; None when every unit is valid
    crs: Any = None  # the CRS the map is written in; the primary dataset sets it
    unit_transform: Any = None  # Affine of the unit grid, one pixel per unit; the primary sets it
    tiled: bool = False  # True: read from tiles (`dira.tiles`); no array over every unit exists
    min_zoom: int = 0  # the widest quadtree view a region read serves

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if not hasattr(cls, "name"):  # a subclass of a named dataset keeps that name
            cls.name = cls.__name__.lower()

    # ---- implement
    @abstractmethod
    def read(
        self, lon: float, lat: float, width_m: float, times: Sequence[int] | None
    ) -> np.ndarray:
        """(T, B, H, W) float32 square `width_m` across, centered on the WGS84 point, every
        band in `bands` order, NaN where there is no data. `times` are indices into `times`
        (None = all; static data returns T = 1)."""

    def region(
        self, fx0: float, fy0: float, fx1: float, fy1: float, out_px: int, times: Sequence[int]
    ) -> np.ndarray:
        """(T, B, out_px, out_px) float32 of the grid box given as fractions of the grid (x right,
        y down), decimated or enlarged to `out_px`, one step per index in `times` (static data
        returns T = 1). The pipeline's own imagery implements it; secondary datasets need not."""
        raise NotImplementedError(f"{self.name} has no region read")

    # ---- override when the data has more to say
    def grid_shape(self) -> tuple[int, int]:
        """(rows, cols) of units that carry data, from the top-left; the rest is padding."""
        return int(self.side), int(self.side)

    def default_times(self, lon: float, lat: float) -> list[int]:
        """Time indices shown at the point when the agent asks for an image without `period`."""
        return [len(self.times) - 1] if self.times else []

    def quality(self, lon: float, lat: float) -> Mapping[str, Sequence] | None:
        """Extra per-time table columns at the point, name -> length-T values (e.g. scenes)."""
        return None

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

    @property
    def cell_m(self) -> float:
        return self.cell_units * float(self.unit_m)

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

    def lonlat(self, unit: int) -> tuple[float, float] | None:
        """WGS84 center of the unit, for the location line; None when not georeferenced."""
        if self.crs is None or self.unit_transform is None:
            return None
        from rasterio.warp import transform

        row, col = divmod(int(unit), int(self.side))
        x, y = self.unit_transform * (col + 0.5, row + 0.5)
        lon, lat = transform(self.crs, "EPSG:4326", [float(x)], [float(y)])
        return float(lon[0]), float(lat[0])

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
