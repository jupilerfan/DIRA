# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The square grid DIRA maps on: units of one size, grouped in square tiles, padded to whole
tiles. A unit's id is `row * side + col`, row 0 at the top."""

from __future__ import annotations

import math
from dataclasses import dataclass

TILE_UNITS_MIN, TILE_UNITS_MAX = 8, 32
MIN_SIDE = 16


@dataclass(frozen=True)
class Grid:
    unit_px: int
    side: int
    tiles_side: int
    tile_units: int
    h_units: int  # unit rows with imagery; the rest of the square is padding
    w_units: int

    @property
    def n_units(self) -> int:
        return self.side * self.side

    @property
    def n_tiles(self) -> int:
        return self.tiles_side * self.tiles_side


def tile_units_for(side: int, tile_units: int | None = None) -> int:
    """Units per tile side of one image. Given: clamped to [TILE_UNITS_MIN, side]. Automatic: the
    power of two at or below side / 4, within [TILE_UNITS_MIN, TILE_UNITS_MAX]."""
    if tile_units is None:
        tile_units = 2 ** int(math.floor(math.log2(max(side // 4, 1))))
        return min(TILE_UNITS_MAX, max(TILE_UNITS_MIN, tile_units))
    return max(TILE_UNITS_MIN, min(tile_units, side))


def tile_units_from(tile_m: float | None, unit_m: float) -> int | None:
    """A tile width in meters as whole units; `None` keeps the automatic tile."""
    return None if tile_m is None else round(tile_m / unit_m)


def side_for(side0: int, tile_units: int) -> int:
    """Units per side of the grid: `side0` padded to whole tiles."""
    return math.ceil(side0 / tile_units) * tile_units


def grid_for(width: int, height: int, unit_px: int, tile_units: int | None = None) -> Grid:
    h_units, w_units = math.ceil(height / unit_px), math.ceil(width / unit_px)
    side0 = max(h_units, w_units)
    if side0 < MIN_SIDE:
        raise ValueError(
            f"{side0} units per side is too few for a map: lower unit_m "
            f"(the image is {width} x {height} px)"
        )
    tile_units = tile_units_for(side0, tile_units)
    side = side_for(side0, tile_units)
    return Grid(unit_px, side, side // tile_units, tile_units, h_units, w_units)
