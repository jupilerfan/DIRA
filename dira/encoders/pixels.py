# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The default encoder: per-band mean and standard deviation inside each unit, plus the mean of
the unit means over its 3 x 3 neighbourhood. Exact statistics, read blockwise, no torch. Every
plane of the raster is a band here, so a time stack yields the whole series per unit. With a
cache directory the features go straight to a memory-mapped .npy, block by block."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
from rasterio.windows import Window

from dira.core import part_path
from dira.dataset import IO_LOCK
from dira.raster import PIXEL_STATS, RasterDataset, source_id

VERSION = "pixels-v1"


class PixelStatsEncoder:
    def __init__(
        self, dataset: RasterDataset, block_units: int = 64, cache_dir: Path | None = None
    ):
        self.ds, self.block_units = dataset, int(block_units)
        self.path = None
        if cache_dir is not None and not dataset.tiled:
            stem, px = dataset.source.stem, dataset.unit_px
            name = f"features-{stem}-{source_id(dataset.source)}-{px}-pixels.npy"
            self.path = Path(cache_dir) / name
        self._feats: np.ndarray | None = None

    def version(self, row0: int, col0: int, rows: int, cols: int) -> str:
        """What `encode_block` of this box reads: a unit of halo around it."""
        box = self.ds.version(row0 - 1, col0 - 1, rows + 2, cols + 2)  # ty: ignore[unresolved-attribute]
        return f"{VERSION}|{self.ds.name}|{box}"

    def encode_block(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        """(rows * cols, 3 * planes) features of a box of units, row-major; the same values
        `encode_all` gives those units, from the box and a unit of halo."""
        ds, px = self.ds, self.ds.unit_px
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = ds.block(row0 - 1, col0 - 1, rows + 2, cols + 2)
            nb = v.shape[0]
            v = v.reshape(nb, rows + 2, px, cols + 2, px)
            mean = np.nanmean(v, axis=(2, 4)).astype(np.float32)
            std = np.nanstd(v[:, 1:-1, :, 1:-1, :], axis=(2, 4)).astype(np.float32)
            total = np.zeros((nb, rows, cols), dtype=np.float32)
            count = np.zeros_like(total)
            for i in range(3):
                for j in range(3):
                    s = mean[:, i : i + rows, j : j + cols]
                    ok = ~np.isnan(s)
                    total += np.where(ok, s, 0.0)
                    count += ok
            near = np.where(count > 0, total / count, np.nan)
        out = np.concatenate([mean[:, 1:-1, 1:-1], std, near], axis=0)
        return out.reshape(PIXEL_STATS * nb, rows * cols).T.astype(np.float32)

    def encode_all(self) -> np.ndarray:
        if self._feats is not None:
            return self._feats
        if self.path is not None and self.path.exists():
            self._feats = np.load(self.path, mmap_mode="r")
            return self._feats
        self._feats = self.compute()
        return self._feats

    def _alloc(self, n: int, d: int) -> np.ndarray:
        if self.path is None:
            return np.full((n, d), np.nan, dtype=np.float32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return np.lib.format.open_memmap(
            part_path(self.path), mode="w+", dtype=np.float32, shape=(n, d)
        )

    def compute(self) -> np.ndarray:
        ds, grid = self.ds, self.ds.grid
        px, h, w = grid.unit_px, grid.h_units, grid.w_units
        src = ds.src
        nb = src.count
        out = self._alloc(grid.n_units, PIXEL_STATS * nb)
        cube = out.reshape(grid.side, grid.side, PIXEL_STATS * nb)  # (row, col, feature)
        cube[h:] = np.nan  # padding rows and columns hold no imagery
        cube[:h, w:] = np.nan
        blocks = [(r0, min(r0 + self.block_units, h)) for r0 in range(0, h, self.block_units)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for r0, r1 in blocks:  # mean and std per unit, straight from the pixels
                rows = (r0 * px, min(r1 * px, ds.height))
                with IO_LOCK:
                    raw = src.read(window=Window.from_slices(rows, (0, ds.width)))
                block = ds.planes(raw)
                full = np.full((nb, (r1 - r0) * px, w * px), np.nan, dtype=np.float32)
                full[:, : block.shape[1], : block.shape[2]] = block
                v = full.reshape(nb, r1 - r0, px, w, px)
                cube[r0:r1, :w, :nb] = np.nanmean(v, axis=(2, 4)).transpose(1, 2, 0)
                cube[r0:r1, :w, nb : 2 * nb] = np.nanstd(v, axis=(2, 4)).transpose(1, 2, 0)
            for r0, r1 in blocks:  # the 3 x 3 mean of unit means, from the rows just written
                lo, hi = max(r0 - 1, 0), min(r1 + 1, h)
                m = np.asarray(cube[lo:hi, :w, :nb])
                m = np.pad(m, ((lo - r0 + 1, r1 + 1 - hi), (1, 1), (0, 0)), constant_values=np.nan)
                total = np.zeros((r1 - r0, w, nb), dtype=np.float32)
                count = np.zeros_like(total)
                for i in range(3):
                    for j in range(3):
                        s = m[i : i + r1 - r0, j : j + w]
                        ok = ~np.isnan(s)
                        total += np.where(ok, s, 0.0)
                        count += ok
                cube[r0:r1, :w, 2 * nb :] = np.where(count > 0, total / count, np.nan)
        if not isinstance(out, np.memmap) or self.path is None:
            return out
        out.flush()
        del cube, out
        os.replace(part_path(self.path), self.path)
        return np.load(self.path, mmap_mode="r")
