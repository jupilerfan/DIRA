# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The default encoder: per-band mean and standard deviation inside each map pixel (a square of
`px` input pixels, the whole number nearest `pixel_m` wide; one input pixel by default), plus the
mean of the pixel means over its 3 x 3 neighbourhood. Exact statistics, read window by window, no
torch. Every plane of the raster is a band here, so a time stack yields the whole series per
pixel."""

from __future__ import annotations

import warnings

import numpy as np

from dira import Encoder
from dira_examples.raster import PIXEL_STATS, RasterDataset, map_px_for


class PixelStatsEncoder(Encoder):
    def __init__(self, dataset: RasterDataset, pixel_m: float | None = None):
        self.ds = dataset
        self.px = map_px_for(dataset.res, pixel_m)
        self.layout = dataset.layout(self.px)

    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        """(rows * cols, 3 * planes) features of a window of map pixels, row-major, from the
        window and one map pixel of halo."""
        ds, px = self.ds, self.px
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = ds.box(row0 - 1, col0 - 1, rows + 2, cols + 2, px)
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
        out = out.reshape(PIXEL_STATS * nb, rows * cols).T.astype(np.float32)
        empty = np.isnan(mean[:, 1:-1, 1:-1]).all(0).ravel()  # no imagery under the pixel
        out[empty] = np.nan
        return out
