# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `Dataset` contract: what a pipeline must implement so the harness can read it.

A dataset returns arrays and declares what it holds; `dira.read` turns that into the one
`read` MCP tool the sub-agents call (`window` is the read behind every table and image), renders
judge and film panels, and writes the tool's description. Subclass, set the class attributes,
and implement the abstract reads (`window`, `region`, ...); override the hooks when the data
has more to say (the clearest date, composite quality). A pipeline lists further datasets, such as a
`BasemapDataset`, in `Pipeline.datasets`; the agent picks one with `type`.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from rasterio.windows import Window

IO_LOCK = threading.Lock()  # around every dataset read from the unit server's threads


def read_clipped(
    src, row0: int, col0: int, size: int, indexes: Sequence[int] | None = None, fill=0
) -> np.ndarray:
    """(bands, size, size) of `indexes` (default: all) from the top-left (row0, col0), `fill`
    outside the raster. A clipped plain window read is about ten times faster than rasterio's
    boundless read on big sparse files."""
    n = len(indexes) if indexes is not None else src.count
    r0, c0 = max(row0, 0), max(col0, 0)
    r1, c1 = min(row0 + size, src.height), min(col0 + size, src.width)
    out = np.full((n, size, size), fill, dtype=src.dtypes[0])
    if r1 > r0 and c1 > c0:
        win = Window.from_slices((r0, r1), (c0, c1))
        out[:, r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = src.read(indexes, window=win)
    return out


class Dataset(ABC):
    name: str  # short dataset name, the `type` a read call may name
    description: str  # one sentence the agent reads first: sensor, period, resolution, place
    bands: dict[str, str]  # band name -> short description; one flat namespace
    times: list[str] | None = None  # labels of the shared time axis; None for static data
    unit_m: float  # side of the square the agent labels, averaged for numbers, outlined in red
    true_color: tuple[str, str, str] | None = None  # bands of the default image
    stretch: tuple  # (lo, hi) of the true-color stretch, scalars or one value per plane
    unit_cell: np.ndarray  # (n_units,) cell id of every unit
    cells: list[dict]  # id, row, col of every cell of the square grid
    unit_xy: np.ndarray | None = None  # (n_units, 2) coordinates for spacing similar picks
    side: int  # units per side of the square grid (unit = row * side + col, row 0 at the top)
    valid: np.ndarray | None = None  # (n_units,) bool: units with imagery, the only ones the loop
    # samples, maps or scores; None when every unit is valid
    crs: Any = None  # the CRS the map is written in; None when the data is not georeferenced

    def region(
        self, fx0: float, fy0: float, fx1: float, fy1: float, out_px: int, times: Sequence[int]
    ) -> np.ndarray:
        """(T, B, out_px, out_px) float32 of the grid box given as fractions of the region
        (x right, y down), decimated or enlarged to `out_px`, every band in `bands` order, one
        step per index in `times` (static data returns T = 1). A pipeline's own imagery implements
        it; secondary datasets such as the basemap need not."""
        raise NotImplementedError(f"{self.name} has no region read")

    @abstractmethod
    def window(self, unit: int, width_m: float, times: Sequence[int] | None) -> np.ndarray:
        """(T, B, H, W) float32 window `width_m` across, centered on the unit's center, every
        band in `bands` order, NaN or a fill value where there is no data. `times` are indices
        into `times` (None = all; static data returns T = 1)."""

    def lonlat(self, unit: int) -> tuple[float, float] | None:
        """WGS84 center of the unit, for the location line; None when unknown."""
        return None

    def unit_transform(self) -> Any:
        """Affine transform of the unit grid (one pixel per unit), for writing the map as a
        raster; None when the data is not georeferenced."""
        return None

    def grid_shape(self) -> tuple[int, int]:
        """(rows, cols) of units that carry data, from the top-left of the grid; the rest of
        the square grid is padding."""
        return int(self.side), int(self.side)

    @property
    def cell_m(self) -> float:
        """Width of a cell in meters, from the grid geometry."""
        cells_side = max(int(c["col"]) for c in self.cells) + 1
        return float(self.side) / cells_side * float(self.unit_m)

    def default_times(self, unit: int) -> list[int]:
        """Time indices shown when the agent asks for an image without `period`."""
        return [len(self.times) - 1] if self.times else []

    def quality(self, unit: int) -> Mapping[str, Sequence] | None:
        """Extra per-time table columns, name -> length-T values (e.g. scenes, valid)."""
        return None

    @property
    def n_units(self) -> int:
        return int(self.unit_cell.shape[0])

    def units_in(self, cells) -> np.ndarray:
        """The valid units of `cells`."""
        m = np.isin(self.unit_cell, np.asarray(cells, dtype=int))
        if self.valid is not None:
            m &= self.valid
        return np.flatnonzero(m)
