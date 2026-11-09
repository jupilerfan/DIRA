# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Several encoders' features side by side, for a pipeline of more than one dataset or
encoder. Every part must share the first part's layout."""

from __future__ import annotations

import numpy as np

from dira import Encoder


class StackEncoder(Encoder):
    def __init__(self, encoders):
        self.encoders = list(encoders)
        self.layout = self.encoders[0].layout
        if any(e.layout != self.layout for e in self.encoders):
            raise ValueError("every stacked encoder must share one layout")

    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        parts = [e.encode(row0, col0, rows, cols) for e in self.encoders]
        return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts], axis=1)
