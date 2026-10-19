# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Several encoders' features side by side, for a pipeline of more than one dataset or
encoder: the dense `encode_all` and, when every part has it, the tiled `encode_box`."""

from __future__ import annotations

import numpy as np

from dira import Encoder


class StackEncoder(Encoder):
    def __init__(self, encoders):
        self.encoders = list(encoders)

    @property
    def concurrent(self) -> bool:
        """Its tiles encode side by side when every part's do."""
        return all(getattr(e, "concurrent", False) for e in self.encoders)

    def encode_all(self) -> np.ndarray:
        parts = [np.asarray(e.encode_all(), dtype=np.float32) for e in self.encoders]
        return np.concatenate(parts, axis=1)

    def encode_box(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        parts = [e.encode_box(row0, col0, rows, cols) for e in self.encoders]
        return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts], axis=1)

    def version(self, row0: int, col0: int, rows: int, cols: int) -> str:
        return "+".join(e.version(row0, col0, rows, cols) for e in self.encoders)
