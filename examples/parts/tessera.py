# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from dira import Encoder, Layout


class TesseraEncoder(Encoder):
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._src = None
        with rasterio.open(self.path) as src:
            self.layout = Layout(src.crs, src.transform, src.height, src.width)

    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        if self._src is None or self._src.closed:
            self._src = rasterio.open(self.path)
        h, w = self.layout.height, self.layout.width
        inside = row0 >= 0 and col0 >= 0 and row0 + rows <= h and col0 + cols <= w
        window = ((row0, row0 + rows), (col0, col0 + cols))
        a = (
            self._src.read(window=window)
            if inside
            else self._src.read(window=window, boundless=True, fill_value=np.nan)
        )
        return a.reshape(a.shape[0], -1).T.astype(np.float32)
