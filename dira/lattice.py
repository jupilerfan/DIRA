# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The lattice shared by the raster families: `side` x `side` units of `unit_px` pixels each,
square cells, the whole box in one raster per time step.

A family subclasses `LatticeDataset`, sets `unit_px` (14 for 1 m NAIP, 28 for 0.5 m pairs) and
`fill`, and implements `src_for(t)` (the rasterio handle of time step `t`) and `planes(arr)`
(a raw read to float32 bands in `bands` order, NaN where there is no data). Everything the
harness needs from a lattice (unit ids, cells, windows, region reads through overviews, cell
views, the unit grid, WGS84 centers, the `valid` mask) lives here once.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dira.dataset import Dataset, read_clipped


class LatticeDataset(Dataset):
    unit_px: int
    fill: int = 0
    side: int
    px: int

    def __init__(
        self,
        unit_cell: np.ndarray,
        unit_xy: np.ndarray,
        valid: np.ndarray | None,
        cells: list[dict],
        side: int,
        cells_side: int,
    ):
        self.unit_cell = np.asarray(unit_cell, dtype=int)
        self.unit_xy = np.asarray(unit_xy, dtype=np.float32)
        self.valid = None if valid is None else np.asarray(valid, dtype=bool)
        self.side = int(side)
        self.px = (self.side // int(cells_side)) * self.unit_px  # cell side in pixels
        self.cells = sorted(cells, key=lambda c: c["id"])

    # ---- what a family supplies
    def src_for(self, t: int):
        raise NotImplementedError

    def planes(self, arr: np.ndarray) -> np.ndarray:
        return arr.astype(np.float32)

    def view_time(self) -> int:
        return len(self.times) - 1 if self.times else 0

    def default_times(self, unit: int) -> list[int]:
        return [self.view_time()] if self.times else []

    # ---- shared geometry
    def _rows(self, times: Sequence[int] | None) -> list[int]:
        if times is not None:
            return [int(t) for t in times]
        return list(range(len(self.times))) if self.times else [0]

    def read_planes(self, row0: int, col0: int, size: int, t: int) -> np.ndarray:
        return self.planes(read_clipped(self.src_for(t), row0, col0, size, fill=self.fill))

    def window_planes(self, row0: int, col0: int, size: int, steps: Sequence[int]) -> np.ndarray:
        """(T, B, size, size) of the `steps`; a family with one file per step reads them in turn."""
        return np.stack([self.read_planes(row0, col0, size, t) for t in steps])

    def window(self, unit: int, width_m: float, times: Sequence[int] | None) -> np.ndarray:
        size = int(round(width_m * self.unit_px / self.unit_m))
        row, col = divmod(int(unit), self.side)
        off = (size - self.unit_px) // 2
        r0, c0 = row * self.unit_px - off, col * self.unit_px - off
        return self.window_planes(r0, c0, size, self._rows(times))

    def region(self, fx0, fy0, fx1, fy1, out_px: int, times: Sequence[int]) -> np.ndarray:
        from rasterio.enums import Resampling
        from rasterio.windows import Window

        n = self.side * self.unit_px  # the lattice covers the whole raster; overviews serve it
        r0, r1 = int(round(fy0 * n)), int(round(fy1 * n))
        c0, c1 = int(round(fx0 * n)), int(round(fx1 * n))
        out = []
        for t in self._rows(times):
            src = self.src_for(t)
            arr = src.read(
                window=Window.from_slices((r0, r1), (c0, c1)),
                out_shape=(src.count, out_px, out_px),
                resampling=Resampling.average,
            )
            out.append(self.planes(arr))
        return np.stack(out)

    def lonlat(self, unit: int) -> tuple[float, float] | None:
        from rasterio.warp import transform

        src = self.src_for(self.view_time())
        row, col = divmod(int(unit), self.side)
        half = self.unit_px // 2
        x, y = src.xy(row * self.unit_px + half, col * self.unit_px + half)
        lon, lat = transform(src.crs, "EPSG:4326", [x], [y])
        return float(lon[0]), float(lat[0])
