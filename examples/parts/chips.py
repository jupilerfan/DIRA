# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from parts.raster import RasterDataset
from rasterio.warp import transform

from dira import Box, Dataset


class Chips(Dataset):
    def __init__(self, paths: Sequence[Path], kind: type[RasterDataset] = RasterDataset, **kwargs):
        self.chips = [kind(p, **kwargs) for p in paths]
        first = self.chips[0]
        self.name, self.bands, self.color = first.name, first.bands, first.color
        self.description, self.crs = first.description, first.crs
        b = np.array([c.bounds for c in self.chips])
        self.centers = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]

    def dates(self) -> list[str]:
        return self.chips[0].dates()

    def read(self, box: Box, bands=None, dates=None, *, width=None, height=None):
        w, s, e, n = box.bounds
        (x,), (y,) = transform(box.crs, self.crs, [(w + e) / 2], [(s + n) / 2])
        i = int(np.argmin(np.hypot(*(self.centers - [x, y]).T)))
        return self.chips[i].read(box, bands, dates, width=width, height=height)
