# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Per-unit values without an array over every unit, for grids too large to hold one: `ByUnit`
computes `x[units]` on demand, `UnitMap` holds values at some units (a tiled run's domain) and a
fill elsewhere. Both index like the dense arrays they stand in for, so `x[units]` code serves
either. An iteration's map is dense (`map_class.npy` over every unit) or, beside `domain.npy`,
aligned to the domain's sorted units, `domain_tiles.json` lists the tiles it maps and
`tile_classes.json` counts each tile's units per class."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

DOMAIN = "domain.npy"
TILES = "domain_tiles.json"
TILE_CLASSES = "tile_classes.json"
MAP = "map_class.npy"
UNC = "uncertainty.npy"
PROBS = "probs.npy"


def positions(sorted_units: np.ndarray, units) -> tuple[np.ndarray, np.ndarray]:
    """(pos, hit): where each of `units` sits in `sorted_units`, and whether it is there."""
    u = np.asarray(units, dtype=np.int64).ravel()
    if not len(sorted_units):
        return np.zeros(len(u), dtype=np.int64), np.zeros(len(u), dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_units, u), len(sorted_units) - 1)
    return pos, sorted_units[pos] == u


def _ids(u) -> tuple[np.ndarray, tuple, bool]:
    a = np.asarray(u, dtype=np.int64)
    return a.ravel(), a.shape, a.ndim == 0


class ByUnit:
    """`fn(units) -> (n, ...)` served as `x[units]`, scalars in and scalars out."""

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, u):
        flat, shape, scalar = _ids(u)
        out = np.asarray(self.fn(flat))
        return out[0] if scalar else out.reshape(shape + out.shape[1:])


class UnitMap:
    """Values at sorted `units`, `fill` at every other unit."""

    def __init__(self, units: np.ndarray, values: np.ndarray, fill):
        self.units = np.asarray(units, dtype=np.int64)
        self.values = np.asarray(values)
        self.fill = fill

    def __len__(self) -> int:
        return len(self.units)

    def __getitem__(self, u):
        flat, shape, scalar = _ids(u)
        out = np.full((len(flat),) + self.values.shape[1:], self.fill, dtype=self.values.dtype)
        pos, hit = positions(self.units, flat)
        out[hit] = self.values[pos[hit]]
        return out[0] if scalar else out.reshape(shape + out.shape[1:])


def save(
    it: Path,
    units: np.ndarray | None,
    map_class: np.ndarray,
    unc: np.ndarray,
    tiles: list[str] | None = None,
    probs: np.ndarray | None = None,
    counts: dict[str, list[int]] | None = None,
) -> None:
    """An iteration's map: dense when `units` is None, else aligned to the domain's units, with
    the class probabilities behind it (`probs`, float16) and each tile's units per class
    (`counts`). Each file lands whole, map_class.npy last: a reader that sees it sees the
    rest."""
    from dira.core import part_path, write_atomic

    def put(name: str, a: np.ndarray) -> None:
        tmp = part_path(it / name)
        np.save(tmp, a)
        os.replace(tmp, it / name)

    if units is not None:
        put(DOMAIN, np.asarray(units, dtype=np.int64))
    if tiles is not None:
        write_atomic(it / TILES, json.dumps(sorted(tiles)))
        write_atomic(it / TILE_CLASSES, json.dumps(counts or {}))
    if probs is not None:
        put(PROBS, np.asarray(probs, dtype=np.float16))
    put(UNC, np.asarray(unc, dtype=np.float32))
    put(MAP, np.asarray(map_class, dtype=np.int16))


def drop(it: Path) -> None:
    """Delete an iteration's map, map_class.npy first: a reader that sees it sees the rest. The
    list of tiles it mapped stays."""
    for name in (MAP, UNC, PROBS, DOMAIN):
        (it / name).unlink(missing_ok=True)


def _over_domain(it: Path, values: np.ndarray, fill):
    """`values` as saved: over every unit, or aligned to the domain beside them."""
    if not (it / DOMAIN).exists():
        return values
    return UnitMap(np.load(it / DOMAIN), values, fill)


def load_map(it: Path):
    """An iteration's class map alone, dense or over the domain."""
    return _over_domain(it, np.load(it / MAP), -1)


def load(it: Path) -> tuple:
    """(map_class, uncertainty) of an iteration: arrays over every unit, or `UnitMap`s over the
    domain (-1 and NaN outside it)."""
    unc = _over_domain(it, np.load(it / UNC), np.nan)
    return load_map(it), unc


def load_probs(it: Path):
    """(units, k) class probabilities of an iteration, NaN where nothing is mapped: an array over
    every unit, or a `UnitMap` over the domain."""
    return _over_domain(it, np.load(it / PROBS), np.nan)


def changed(prev: Path, cur: Path) -> float | None:
    """The share of the units mapped in both iterations whose class differs; None when either
    map is gone or they share no mapped unit."""
    if not (prev / MAP).exists() or not (cur / MAP).exists():
        return None
    a, b = load_map(prev), load_map(cur)
    if isinstance(b, UnitMap):
        cb, ca = b.values, np.asarray(a[b.units])
    elif isinstance(a, UnitMap):
        ca, cb = a.values, np.asarray(b[a.units])
    else:
        ca, cb = np.asarray(a), np.asarray(b)
    both = (ca >= 0) & (cb >= 0)
    return float((ca[both] != cb[both]).mean()) if both.any() else None


def tiles(it: Path) -> list[str] | None:
    """The tiles an iteration mapped; None before any map or on a dense grid."""
    path = it / TILES
    return json.loads(path.read_text()) if path.exists() else None


def tile_classes(it: Path) -> dict[str, list[int]]:
    """Each tile's units per class in an iteration's map; none before any map, on an empty map
    or on a dense grid."""
    path = it / TILE_CLASSES
    return json.loads(path.read_text()) if path.exists() else {}
