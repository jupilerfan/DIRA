# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from dira.layout import WINDOW, Layout

FEATURES = "features"
PIXELS = "pixels.npy"
PROBS = "probs.npy"


def _put(path: Path, a: np.ndarray) -> None:
    from dira.core import part_path

    tmp = part_path(path)
    np.save(tmp, a)
    os.replace(tmp, path)


def encode_window(root: Path, encoder, window) -> Path:
    r0, c0, h, w = (int(v) for v in window)
    path = feature_path(root, window)
    if not path.exists():
        F = np.asarray(encoder.encode(r0, c0, h, w), dtype=np.float32)
        if F.ndim != 2 or F.shape[0] != h * w:
            raise ValueError(f"encode({r0}, {c0}, {h}, {w}) -> {F.shape}, expected ({h * w}, d)")
        path.parent.mkdir(parents=True, exist_ok=True)
        _put(path, F)
    return path


def valid(F: np.ndarray, window, width: int) -> tuple[np.ndarray, np.ndarray]:
    r0, c0, w = int(window[0]), int(window[1]), int(window[3])
    ok = ~np.isnan(np.asarray(F)).all(1)
    rows, cols = np.divmod(np.flatnonzero(ok), w)
    return ((r0 + rows) * width + c0 + cols).astype(np.int64), np.asarray(F[ok])


def window_features(root: Path, encoder, window) -> tuple[np.ndarray, np.ndarray]:
    F = np.load(encode_window(root, encoder, window), mmap_mode="r")
    return valid(F, window, encoder.layout.width)


def save(it: Path, pixels: np.ndarray, probs: np.ndarray) -> None:
    _put(it / PIXELS, np.asarray(pixels, dtype=np.int64))
    _put(it / PROBS, np.asarray(probs, dtype=np.float16))


def classes_of(probs: np.ndarray) -> np.ndarray:
    return np.asarray(probs).argmax(1).astype(np.int16)


def uncertainty_of(probs: np.ndarray) -> np.ndarray:
    return 1.0 - np.asarray(probs).max(1).astype(np.float32)


class Map:
    def __init__(self, it: Path, layout: Layout):
        self.layout = layout
        self.pixels = np.load(it / PIXELS)
        self.probs = np.load(it / PROBS)
        self.map_class = classes_of(self.probs)
        self.uncertainty = uncertainty_of(self.probs)
        self._places: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.pixels)

    @property
    def places(self) -> np.ndarray:
        if self._places is None:
            self._places = self.layout.places(self.pixels)
        return self._places

    def rows(self, lon, lat) -> np.ndarray:
        return rows_of(self.pixels, self.layout.pixels(lon, lat))


def rows_of(pixels: np.ndarray, flat) -> np.ndarray:
    flat = np.asarray(flat, dtype=np.int64).ravel()
    if not len(pixels):
        return np.full(len(flat), -1, dtype=np.int64)
    pos = np.minimum(np.searchsorted(pixels, flat), len(pixels) - 1)
    return np.where((pixels[pos] == flat) & (flat >= 0), pos, -1)


def changed(prev: Path, cur: Path) -> float | None:
    if not (prev / PROBS).exists() or not (cur / PROBS).exists():
        return None
    pa, pb = np.load(prev / PIXELS), np.load(cur / PIXELS)
    common, ia, ib = np.intersect1d(pa, pb, assume_unique=True, return_indices=True)
    a = classes_of(np.load(prev / PROBS)[ia])
    b = classes_of(np.load(cur / PROBS)[ib])
    both = (a >= 0) & (b >= 0)
    return float((a[both] != b[both]).mean()) if both.any() else None


def feature_path(root: Path, window) -> Path:
    r0, c0, h, w = (int(v) for v in window)
    return Path(root) / FEATURES / f"r{r0}c{c0}h{h}w{w}.npy"


class Features:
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
