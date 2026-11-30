# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import math
import warnings

import numpy as np

from dira import Box, Encoder, Layout
from dira_examples.raster import PIXEL_STATS, RasterDataset, map_px_for


class PixelStatsEncoder(Encoder):
    def __init__(self, dataset: RasterDataset, pixel_m: float | None = None):
        self.ds = dataset
        self.px = map_px_for(dataset.res, pixel_m)
        t = dataset.transform
        self.layout = Layout.over(dataset.crs, dataset.bounds, self.px * math.hypot(t.a, t.d))

    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        px, t = self.px, self.layout.transform
        west, north = t * (col0 - 1, row0 - 1)
        east, south = t * (col0 + cols + 1, row0 + rows + 1)
        box = Box(self.layout.crs, (west, south, east, north))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v, _ = self.ds.read(box, width=(cols + 2) * px, height=(rows + 2) * px)
            nb = v.shape[0] * v.shape[1]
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
        out = out.reshape(PIXEL_STATS * nb, rows * cols).T.astype(np.float32)
        empty = np.isnan(mean[:, 1:-1, 1:-1]).all(0).ravel()
        out[empty] = np.nan
        return out
