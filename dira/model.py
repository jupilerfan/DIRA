# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The fitted model, with numpy alone: what a pickled model needs to predict, on a cluster
node as in the loop."""

from __future__ import annotations

import numpy as np

CHUNK = 200_000


class Fitted:
    """Wraps a trainer's model: imputes NaN, maps compact class codes back to all K classes."""

    def __init__(self, model, present: np.ndarray, medians: np.ndarray, k: int):
        self.model, self.present, self.medians, self.k = model, present, medians, k

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), self.k), dtype=np.float32)
        for i in range(0, len(X), CHUNK):
            Xi = np.asarray(X[i : i + CHUNK], dtype=np.float32)
            nan = np.isnan(Xi)
            if nan.any():
                Xi = np.where(nan, self.medians, Xi)
            if self.model is None:
                out[i : i + CHUNK, self.present[0]] = 1.0
            else:
                out[i : i + CHUNK, self.present] = self.model.predict_proba(Xi)
        return out
