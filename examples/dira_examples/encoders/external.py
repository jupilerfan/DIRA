# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Features computed by another process: torch never loads in the harness (its libomp clashes
with the one scikit-learn brings and deadlocks), so heavy encoders run as `python -m ...` and
write a .npy the harness memory-maps."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from dira import Encoder


class SubprocessEncoder(Encoder):
    def __init__(self, command: list[str], path: Path):
        self.command, self.path = [str(c) for c in command], Path(path)
        self._feats: np.ndarray | None = None

    def encode_all(self) -> np.ndarray:
        if self._feats is None:
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(self.command, check=True, stdout=subprocess.DEVNULL)
            self._feats = np.load(self.path, mmap_mode="r")
        return self._feats
