# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The map's pixels, set by the encoder: a CRS, the affine transform of the top-left corner and
pixel size, and the height and width. One map pixel is one row of features."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

WINDOW = 256  # map pixels per side of the windows the loop encodes and predicts


@dataclass(frozen=True)
class Layout:
    crs: Any
    transform: Any  # rasterio Affine: top-left corner and pixel size, in crs units
    height: int
    width: int

    @classmethod
    def over(cls, crs, bounds, pixel_m: float) -> Layout:
        """Square pixels `pixel_m` wide over `bounds` (west, south, east, north), from the
        top-left corner."""
        from rasterio.transform import from_origin

        west, south, east, north = (float(v) for v in bounds)
        p = float(pixel_m)
        h = max(1, math.ceil((north - south) / p - 1e-9))
        w = max(1, math.ceil((east - west) / p - 1e-9))
        return cls(crs, from_origin(west, north, p, p), h, w)

    @property
    def n(self) -> int:
        return self.height * self.width

    @property
    def pixel_m(self) -> float:
        """The side of a pixel in meters; in a geographic CRS, at the map's middle latitude."""
        from rasterio import CRS

        t = self.transform
        across, down = math.hypot(t.a, t.d), math.hypot(t.b, t.e)  # also for a rotated grid
        if self.crs is None or not CRS.from_user_input(self.crs).is_geographic:
            return across
        _, lat = t * (self.width / 2, self.height / 2)
        return (across * math.cos(math.radians(lat)) + down) / 2 * 111_320

    def pixels(self, lon, lat) -> np.ndarray:
        """(n,) flat index `row * width + col` of the pixel holding each WGS84 place; -1 off
        the map."""
        from rasterio.warp import transform

        lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
        lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
        if not len(lon):
            return np.zeros(0, dtype=np.int64)
        xs, ys = transform("EPSG:4326", self.crs, lon.tolist(), lat.tolist())
        cols, rows = ~self.transform * (np.asarray(xs), np.asarray(ys))
        rows, cols = np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)
        ok = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        return np.where(ok, rows * self.width + cols, -1)

    def places(self, flat) -> np.ndarray:
        """(n, 2) WGS84 lon and lat of the centres of the flat pixels."""
        from rasterio.warp import transform

        rows, cols = np.divmod(np.asarray(flat, dtype=np.int64).ravel(), self.width)
        if not len(rows):
            return np.zeros((0, 2), dtype=np.float64)
        xs, ys = self.transform * (cols + 0.5, rows + 0.5)
        lon, lat = transform(self.crs, "EPSG:4326", np.ravel(xs).tolist(), np.ravel(ys).tolist())
        return np.stack([lon, lat], 1).astype(np.float64)

    def windows(self, size: int = WINDOW) -> list[tuple[int, int, int, int]]:
        """(row0, col0, rows, cols) of every window, row by row; edge windows are smaller."""
        return [
            (r, c, min(size, self.height - r), min(size, self.width - c))
            for r in range(0, self.height, size)
            for c in range(0, self.width, size)
        ]

    def window_of(self, flat: int, size: int = WINDOW) -> tuple[int, int, int, int]:
        """The window of `windows(size)` that holds the flat pixel."""
        r, c = divmod(int(flat), self.width)
        r0, c0 = r // size * size, c // size * size
        return r0, c0, min(size, self.height - r0), min(size, self.width - c0)
