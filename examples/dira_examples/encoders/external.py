# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Features computed by another process: torch never loads in the harness (its libomp clashes
with the one scikit-learn brings and deadlocks), so heavy encoders run as `python -m ...` and
write a (height, width, d) .npy over the layout, which the harness memory-maps and serves window
by window."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from dira import Encoder, Layout


class SubprocessEncoder(Encoder):
    def __init__(self, command: list[str], path: Path, layout: Layout):
        self.command, self.path, self.layout = [str(c) for c in command], Path(path), layout
        self._feats: np.ndarray | None = None

    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        if self._feats is None:
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(self.command, check=True, stdout=subprocess.DEVNULL)
            self._feats = np.load(self.path, mmap_mode="r")
        F = self._feats[row0 : row0 + rows, col0 : col0 + cols]
        return np.asarray(F, dtype=np.float32).reshape(rows * cols, -1)
