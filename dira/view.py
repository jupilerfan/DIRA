# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shapely.geometry import box as rectangle
from shapely.ops import transform

from dira import render
from dira.dataset import box_at
from dira.layout import Box, transformer


@dataclass(frozen=True)
class View:
    box: Box
    px: int = render.OUT_PX

    @classmethod
    def at(cls, crs, lon: float, lat: float, width_m: float, px: int = render.OUT_PX) -> View:
        return cls(box_at(crs, lon, lat, width_m), px)

    @classmethod
    def of(cls, crs, view, px: int = render.OUT_PX) -> View:
        if not isinstance(view, (list, tuple)) or len(view) != 4:
            raise ValueError("view is [west, south, east, north] in degrees")
        bounds = transformer("EPSG:4326", crs).transform_bounds(*[float(v) for v in view])
        return cls(Box(crs, bounds), px)

    @property
    def crs(self):
        return self.box.crs

    def size(self) -> tuple[int, int]:
        west, south, east, north = self.box.bounds
        return render.size_for(east - west, north - south, self.px)

    def ground(self, x, y) -> tuple[float, float]:
        west, south, east, north = self.box.bounds
        w, h = self.size()
        return west + (east - west) * float(x) / w, north - (north - south) * float(y) / h

    def point(self, x, y) -> tuple[float, float]:
        lon, lat = transformer(self.crs, "EPSG:4326").transform(*self.ground(x, y))
        return float(lon), float(lat)

    def pixel(self, lon, lat):
        west, south, east, north = self.box.bounds
        w, h = self.size()
        gx, gy = transformer("EPSG:4326", self.crs).transform(lon, lat)
        return (gx - west) * w / (east - west), (north - gy) * h / (north - south)

    def zoom(self, z) -> View:
        if not isinstance(z, (list, tuple)) or len(z) != 4 or not (z[0] < z[2] and z[1] < z[3]):
            raise ValueError("zoom is [left, top, right, bottom] in pixels of your view")
        box = Box(self.crs, (*self.ground(z[0], z[3]), *self.ground(z[2], z[1])))
        return View(box, self.px)


def pick_square(lon: float, lat: float, unit_m: float, crs) -> Any:
    square = rectangle(*box_at(crs, lon, lat, unit_m).bounds)
    return transform(transformer(crs, "EPSG:4326").transform, square)
