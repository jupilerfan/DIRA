# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""What an iteration maps. The map's pixels come from the encoder's `Layout`, and the encoder's
`windows(iteration, rng)` says which of the layout's windows an iteration encodes and predicts:
every one by default. Each window's features are kept in the run (`features/`), so a window is
encoded once. Pixels whose features are all NaN hold no imagery and get no class. An iteration's map
covers the pixels of its windows that hold imagery: `pixels.npy` (flat ids in the layout,
sorted), `map_class.npy`, `uncertainty.npy` and `probs.npy`, row for row."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from dira.layout import WINDOW, Layout

FEATURES = "features"
PIXELS = "pixels.npy"
MAP = "map_class.npy"
UNC = "uncertainty.npy"
PROBS = "probs.npy"


def _put(path: Path, a: np.ndarray) -> None:
    from dira.core import part_path

    tmp = part_path(path)
    np.save(tmp, a)
    os.replace(tmp, path)


def encode_window(root: Path, encoder, window) -> Path:
    """The kept features of one window, encoded the first time the run asks for them."""
    r0, c0, h, w = (int(v) for v in window)
    path = feature_path(root, window)
    if not path.exists():
        F = np.asarray(encoder.encode(r0, c0, h, w), dtype=np.float32)
        if F.ndim != 2 or F.shape[0] != h * w:
            raise ValueError(f"encode({r0}, {c0}, {h}, {w}) -> {F.shape}, expected ({h * w}, d)")
        path.parent.mkdir(parents=True, exist_ok=True)
        _put(path, F)
    return path


def window_features(root: Path, encoder, window) -> tuple[np.ndarray, np.ndarray]:
    """(pixels, features) of one window: the flat ids of its pixels that hold imagery and their
    features. Encoded once per run, then read from `features/`."""
    lay: Layout = encoder.layout
    w = int(window[3])
    F = np.load(encode_window(root, encoder, window), mmap_mode="r")
    r0, c0 = int(window[0]), int(window[1])
    ok = ~np.isnan(np.asarray(F)).all(1)
    rows, cols = np.divmod(np.flatnonzero(ok), w)
    return ((r0 + rows) * lay.width + c0 + cols).astype(np.int64), np.asarray(F[ok])


def save(it: Path, pixels: np.ndarray, map_class: np.ndarray, unc, probs) -> None:
    """An iteration's map over `pixels` (sorted), map_class.npy last: a reader that sees it sees
    the rest."""
    _put(it / PIXELS, np.asarray(pixels, dtype=np.int64))
    _put(it / PROBS, np.asarray(probs, dtype=np.float16))
    _put(it / UNC, np.asarray(unc, dtype=np.float32))
    _put(it / MAP, np.asarray(map_class, dtype=np.int16))


def drop(it: Path) -> None:
    """Delete an iteration's map, map_class.npy first: a reader that sees it sees the rest."""
    for name in (MAP, UNC, PROBS, PIXELS):
        (it / name).unlink(missing_ok=True)


class Map:
    """An iteration's map: `pixels` (n,) flat ids, sorted, and row for row `map_class`,
    `uncertainty` and `probs`; `places` their WGS84 centres."""

    def __init__(self, it: Path, layout: Layout):
        self.layout = layout
        self.pixels = np.load(it / PIXELS)
        self.map_class = np.load(it / MAP)
        self.uncertainty = np.load(it / UNC)
        self.probs = np.load(it / PROBS, mmap_mode="r")
        self._places: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.pixels)

    @property
    def places(self) -> np.ndarray:
        if self._places is None:
            self._places = self.layout.places(self.pixels)
        return self._places

    def rows(self, lon, lat) -> np.ndarray:
        """(n,) the map row of each WGS84 place; -1 off the map."""
        return rows_of(self.pixels, self.layout.pixels(lon, lat))


def rows_of(pixels: np.ndarray, flat) -> np.ndarray:
    """(n,) the position of each flat id in the sorted `pixels`; -1 when it is not there."""
    flat = np.asarray(flat, dtype=np.int64).ravel()
    if not len(pixels):
        return np.full(len(flat), -1, dtype=np.int64)
    pos = np.minimum(np.searchsorted(pixels, flat), len(pixels) - 1)
    return np.where((pixels[pos] == flat) & (flat >= 0), pos, -1)


def changed(prev: Path, cur: Path) -> float | None:
    """The share of the pixels mapped in both iterations whose class differs; None when either
    map is gone or they share no mapped pixel."""
    if not (prev / MAP).exists() or not (cur / MAP).exists():
        return None
    pa, pb = np.load(prev / PIXELS), np.load(cur / PIXELS)
    common, ia, ib = np.intersect1d(pa, pb, assume_unique=True, return_indices=True)
    a, b = np.load(prev / MAP)[ia], np.load(cur / MAP)[ib]
    both = (a >= 0) & (b >= 0)
    return float((a[both] != b[both]).mean()) if both.any() else None


def feature_path(root: Path, window) -> Path:
    r0, c0, h, w = (int(v) for v in window)
    return Path(root) / FEATURES / f"r{r0}c{c0}h{h}w{w}.npy"


class Features:
    """The kept features of `pixels` (flat ids, each in an encoded window of the layout's
    `windows()`), indexed like an (n, d) array: `F[rows]`."""

    def __init__(self, root: Path, layout: Layout, pixels: np.ndarray):
        self.root, self.layout, self.pixels = Path(root), layout, np.asarray(pixels)
        self._open: dict[tuple, np.ndarray] = {}

    def _window(self, r0: int, c0: int) -> tuple[np.ndarray, int]:
        lay = self.layout
        h, w = min(WINDOW, lay.height - r0), min(WINDOW, lay.width - c0)
        key = (r0, c0, h, w)
        if key not in self._open:
            self._open[key] = np.load(feature_path(self.root, key), mmap_mode="r")
        return self._open[key], w

    @property
    def shape(self) -> tuple[int, int]:
        if not len(self.pixels):
            return (0, 0)
        return (len(self.pixels), int(self[np.array([0])].shape[1]))

    def __len__(self) -> int:
        return len(self.pixels)

    def __getitem__(self, rows) -> np.ndarray:
        flat = self.pixels[np.asarray(rows, dtype=np.int64).ravel()]
        r, c = np.divmod(flat, self.layout.width)
        r0, c0 = r // WINDOW * WINDOW, c // WINDOW * WINDOW
        out = None
        for a, b in sorted(set(zip(r0.tolist(), c0.tolist()))):
            sel = (r0 == a) & (c0 == b)
            F, w = self._window(a, b)
            if out is None:
                out = np.full((len(flat), F.shape[1]), np.nan, dtype=np.float32)
            out[sel] = F[(r[sel] - a) * w + (c[sel] - b)]
        return out if out is not None else np.zeros((0, 0), dtype=np.float32)
