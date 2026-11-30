# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

WINDOW = 256


def crs_text(crs) -> str:
    authority = crs.to_authority(confidence_threshold=100)
    return ":".join(authority) if authority else crs.to_wkt()


@lru_cache(maxsize=32)
def _transformer(src_crs, dst_crs):
    from pyproj import Transformer

    return Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def transformer(src_crs, dst_crs):
    from rasterio import CRS

    return _transformer(CRS.from_user_input(src_crs), CRS.from_user_input(dst_crs))


@dataclass(frozen=True)
class Box:
    crs: Any
    bounds: tuple[float, float, float, float]

    def __post_init__(self):
        from rasterio import CRS

        try:
            west, south, east, north = (float(v) for v in self.bounds)
        except (TypeError, ValueError):
            raise ValueError("box bounds must be [west, south, east, north]") from None
        if not all(math.isfinite(v) for v in (west, south, east, north)) or not (
            west < east and south < north
        ):
            raise ValueError("box bounds must be finite, with west < east and south < north")
        object.__setattr__(self, "bounds", (west, south, east, north))
        object.__setattr__(self, "crs", CRS.from_user_input(self.crs))

    @classmethod
    def from_dict(cls, value) -> Box:
        if not isinstance(value, dict) or set(value) != {"crs", "bounds"}:
            raise ValueError("give region as a box with crs and bounds [west, south, east, north]")
        return cls(value["crs"], value["bounds"])

    def as_dict(self) -> dict:
        return {"crs": crs_text(self.crs), "bounds": list(self.bounds)}

    def require_meters(self) -> None:
        if not self.crs.is_projected or self.crs.linear_units_factor[1] != 1.0:
            raise ValueError(f"region.crs must be projected in meters: {self.crs}")


@dataclass(frozen=True)
class Layout:
    crs: Any
    transform: Any
    height: int
    width: int

    @classmethod
    def over(cls, crs, bounds, pixel_m: float) -> Layout:
        from rasterio.transform import from_origin

        west, south, east, north = (float(v) for v in bounds)
        p = float(pixel_m)
        h = max(1, math.ceil((north - south) / p - 1e-9))
        w = max(1, math.ceil((east - west) / p - 1e-9))
        return cls(crs, from_origin(west, north, p, p), h, w)

    @property
    def pixel_m(self) -> float:
        from rasterio import CRS

        t = self.transform
        across, down = math.hypot(t.a, t.d), math.hypot(t.b, t.e)
        if self.crs is None or not CRS.from_user_input(self.crs).is_geographic:
            return across
        _, lat = t * (self.width / 2, self.height / 2)
        return (across * math.cos(math.radians(lat)) + down) / 2 * 111_320

    def pixels(self, lon, lat) -> np.ndarray:
        lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
        lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
        if not len(lon):
            return np.zeros(0, dtype=np.int64)
        xs, ys = transformer("EPSG:4326", self.crs).transform(lon, lat)
        cols, rows = ~self.transform * (np.asarray(xs), np.asarray(ys))
        rows, cols = np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)
        ok = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        return np.where(ok, rows * self.width + cols, -1)

    def places(self, flat) -> np.ndarray:
        rows, cols = np.divmod(np.asarray(flat, dtype=np.int64).ravel(), self.width)
        if not len(rows):
            return np.zeros((0, 2), dtype=np.float64)
        xs, ys = self.transform * (cols + 0.5, rows + 0.5)
        lon, lat = transformer(self.crs, "EPSG:4326").transform(xs, ys)
        return np.stack([lon, lat], 1).astype(np.float64)

    def centered_window(self, bounds) -> tuple[int, int, int, int]:
        t = self.transform
        if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError("centered windows require a north-up grid")
        west, south, east, north = bounds
        w, h = max(1, round((east - west) / t.a)), max(1, round((south - north) / t.e))
        cx, cy = ~t * ((west + east) / 2, (south + north) / 2)
        c, r = (math.floor(v - n / 2 + 0.5 + 1e-6) for v, n in ((cx, w), (cy, h)))
        return r, c, h, w

    def span(self, region) -> tuple[int, int, int, int]:
        west, south, east, north = (
            region.bounds
            if region.crs == self.crs
            else transformer(region.crs, self.crs).transform_bounds(*region.bounds)
        )
        if west > east:
            return 0, 0, self.height, self.width
        corners = [~self.transform * (x, y) for x in (west, east) for y in (south, north)]
        cols, rows = zip(*corners)
        r0, r1, c0, c1 = min(rows), max(rows), min(cols), max(cols)

        def clip(v: float, n: int) -> int:
            return min(max(int(v), 0), n)

        return (
            clip(math.floor(r0), self.height),
            clip(math.floor(c0), self.width),
            clip(math.ceil(r1), self.height),
            clip(math.ceil(c1), self.width),
        )

    def in_region(self, region, pixels) -> np.ndarray:
        rows, cols = np.divmod(np.asarray(pixels, dtype=np.int64), self.width)
        xs, ys = self.transform * (cols + 0.5, rows + 0.5)
        if not len(rows):
            return np.zeros(0, dtype=bool)
        if self.crs != region.crs:
            xs, ys = transformer(self.crs, region.crs).transform(xs, ys)
        west, south, east, north = region.bounds
        xs, ys = np.asarray(xs), np.asarray(ys)
        return (
            (rows >= 0)
            & (rows < self.height)
            & (cols >= 0)
            & (cols < self.width)
            & (xs >= west)
            & (xs <= east)
            & (ys >= south)
            & (ys <= north)
        )

    def windows(self, size: int = WINDOW) -> list[tuple[int, int, int, int]]:
        return [
            (r, c, min(size, self.height - r), min(size, self.width - c))
            for r in range(0, self.height, size)
            for c in range(0, self.width, size)
        ]

    def window_of(self, flat: int, size: int = WINDOW) -> tuple[int, int, int, int]:
        r, c = divmod(int(flat), self.width)
        r0, c0 = r // size * size, c // size * size
        return r0, c0, min(size, self.height - r0), min(size, self.width - c0)


BBox = tuple[float, float, float, float]


def wgs84(box: Box) -> BBox:
    w, s, e, n = (
        v * 1e7
        for v in transformer(box.crs, "EPSG:4326").transform_bounds(*box.bounds, densify_pts=100)
    )
    return math.floor(w) / 1e7, math.floor(s) / 1e7, math.ceil(e) / 1e7, math.ceil(n) / 1e7


def in_bbox(b: BBox, lon: float, lat: float) -> bool:
    return b[0] <= lon <= b[2] and b[1] <= lat <= b[3]


def meets(a: BBox, b: BBox) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def clipped(region: Box, box: Box) -> BBox | None:
    bw, bs, be, bn = transformer(box.crs, region.crs).transform_bounds(*box.bounds)
    w, s, e, n = region.bounds
    w, s, e, n = max(w, bw), max(s, bs), min(e, be), min(n, bn)
    return (w, s, e, n) if w < e and s < n else None


def inside(region: Box, lon: float, lat: float) -> bool:
    x, y = transformer("EPSG:4326", region.crs).transform(float(lon), float(lat))
    west, south, east, north = region.bounds
    return west <= x <= east and south <= y <= north


def fracs(region: Box, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    if not len(lon):
        return np.zeros(0), np.zeros(0)
    west, south, east, north = region.bounds
    xs, ys = transformer("EPSG:4326", region.crs).transform(lon, lat)
    return (np.asarray(xs) - west) / (east - west), (north - np.asarray(ys)) / (north - south)


def overlaps(span, window) -> bool:
    r0, c0, r1, c1 = span
    r, c, h, w = window
    return r0 < r1 and c0 < c1 and r < r1 and r + h > r0 and c < c1 and c + w > c0
