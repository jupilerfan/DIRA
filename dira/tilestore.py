# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Features of a tiled dataset, encoded and cached tile by tile: nothing holds an array over
every unit. A tile's features are keyed by the versions of what its box read, so a replaced or
newly arrived tile re-encodes only itself and the neighbours whose edges it touches."""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import numpy as np

from dira.core import evict_oldest, part_path

ENCODING = threading.BoundedSemaphore(4)  # tiles encoding at once: each holds its features
_POOL: list[ThreadPoolExecutor] = []


def pool() -> ThreadPoolExecutor:
    """One thread per core this process may use, shared by every feature store."""
    if not _POOL:
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        _POOL.append(ThreadPoolExecutor(n or 1, thread_name_prefix="dira-tiles"))
    return _POOL[0]


def groups_of(keys: np.ndarray):
    """(key, positions) for each distinct value of `keys`, from one sort."""
    order = np.argsort(keys, kind="stable")
    uk, start = np.unique(keys[order], return_index=True)
    return zip(uk.tolist(), np.split(order, start[1:]))


class FeatureStore:
    """A tiled dataset's features, indexed like the dense (n_units, d) array: `F[units]`. Each
    arrived tile's box is encoded once (`encoder.encode_box`) into `root/<tile>-<key>.npy`, the
    key hashing what the box read, so a new or replaced tile re-encodes only itself and the
    neighbours it overlaps. A unit on two tiles' edges reads from the first. With `max_bytes`,
    the tile files read longest ago go once the folder outgrows it (to 90%)."""

    def __init__(self, ds, encoder, root: Path, cache: int = 64, max_bytes: int = 0):
        if not hasattr(encoder, "encode_box"):
            raise TypeError(
                f"{type(encoder).__name__} has no encode_box: a tiled dataset needs an encoder "
                "that encodes a box of units"
            )
        self.ds, self.encoder, self.root = ds, encoder, Path(root)
        self._open: OrderedDict[str, np.ndarray] = OrderedDict()
        self._keys: dict[tuple[str, int], str] = {}
        self._cache = cache
        self._lock = threading.Lock()
        self.max_bytes = max_bytes
        self._bytes: int | None = None  # the folder's size, counted at a capped store's first write
        self._trimming = threading.Lock()
        self._encoding: dict[Path, threading.Lock] = {}

    def path(self, tile: str) -> Path:
        key = (tile, self.ds.epoch)
        name = self._keys.get(key)
        if name is None:
            r0, c0, r1, c1 = self.ds.tile_box(tile)
            v = self.encoder.version(r0, c0, r1 - r0, c1 - c0)
            h = hashlib.sha1(v.encode(), usedforsecurity=False).hexdigest()[:16]
            name = self._keys[key] = f"{tile}-{h}.npy"
        return self.root / name

    def tile(self, tile: str) -> np.ndarray:
        path = self.path(tile)
        with self._lock:
            hit = self._open.get(str(path))
            if hit is not None:
                self._open.move_to_end(str(path))
                return hit
        try:
            X = np.load(path, mmap_mode="r")  # a read pages in only the rows it takes
            if self.max_bytes:
                with suppress(OSError):
                    os.utime(path)  # read now: the trim drops the tiles read longest ago
        except FileNotFoundError:  # never encoded, or trimmed
            X = self._encode(tile, path)
        with self._lock:
            self._open[str(path)] = X
            while len(self._open) > self._cache:
                self._open.popitem(last=False)
        return X

    def _encode(self, tile: str, path: Path) -> np.ndarray:
        with self._lock:
            lock = self._encoding.setdefault(path, threading.Lock())
        try:
            with lock:  # concurrent cold reads of one tile wait for one encode
                with suppress(FileNotFoundError):
                    return np.load(path, mmap_mode="r")
                r0, c0, r1, c1 = self.ds.tile_box(tile)
                with ENCODING:
                    X = np.asarray(self.encoder.encode_box(r0, c0, r1 - r0, c1 - c0), np.float32)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = part_path(path)
                    np.save(tmp, X)
                    os.replace(tmp, path)
                if self.max_bytes:
                    self._wrote(path.stat().st_size)
                with suppress(FileNotFoundError):  # else trimmed already: it stays in memory
                    X = np.load(path, mmap_mode="r")
                return X
        finally:  # later reads find the file
            with self._lock:
                self._encoding.pop(path, None)

    def _wrote(self, size: int) -> None:
        with self._lock:
            if self._bytes is not None:
                self._bytes += size
            due = self._bytes is None or self._bytes > self.max_bytes
        if due and self._trimming.acquire(blocking=False):  # one trim at a time
            try:
                first = self._bytes is None
                self._bytes = self.trim(self.max_bytes if first else int(self.max_bytes * 0.9))
            finally:
                self._trimming.release()

    def trim(self, max_bytes: int) -> int:
        """Delete the tile files read longest ago until the folder holds at most `max_bytes`;
        returns the bytes left. A deleted tile encodes again the next time it is read."""
        files = []
        try:
            with os.scandir(self.root) as it:
                for e in it:
                    if e.name.endswith(".npy") and e.is_file():
                        st = e.stat()
                        files.append((st.st_mtime, st.st_size, e.path))
        except FileNotFoundError:
            return 0
        return evict_oldest(files, max_bytes)

    def ensure(self, tiles) -> None:
        """Fetch what the tiles not yet encoded read, side by side; they encode when read."""
        missing = [t for t in tiles if not self.path(t).exists()]
        if missing:
            self.ds.prefetch(missing)

    def __getitem__(self, units):
        u = np.asarray(units, dtype=np.int64)
        flat = u.ravel()
        at_tile = self.ds.tile_index(flat)
        if (at_tile < 0).any():
            bad = flat[at_tile < 0][:5].tolist()
            raise ValueError(f"units outside the arrived tiles: {bad}")
        ids, boxes = self.ds.tile_boxes()
        groups = list(groups_of(at_tile))
        if len(groups) > 1 and getattr(self.encoder, "concurrent", False):
            for j, _ in groups:  # keys first, here: they read the tile listing
                self.path(ids[j])
            loaded = pool().map(self.tile, [ids[j] for j, _ in groups])  # side by side, in order
        else:
            loaded = (self.tile(ids[j]) for j, _ in groups)
        rows, cols = np.divmod(flat, int(self.ds.side))
        out = None
        for (j, at), X in zip(groups, loaded):
            if out is None:
                out = np.empty((len(flat), X.shape[1]), dtype=np.float32)
            r0, c0, _, c1 = boxes[j]
            out[at] = X[(rows[at] - r0) * (c1 - c0) + cols[at] - c0]
        if out is None:
            return np.zeros((0, 0), dtype=np.float32)
        return out[0] if u.ndim == 0 else out.reshape(u.shape + (out.shape[1],))
