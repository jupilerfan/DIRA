# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The default trainer: a random forest over the encoder's features, balanced and
confidence-weighted by the harness before `fit` is called."""

from __future__ import annotations

import numpy as np

from dira.core import Model


class RandomForestTrainer:
    DEFAULT = dict(
        n_estimators=300, max_features="sqrt", min_samples_leaf=1, n_jobs=-1, random_state=42
    )

    def __init__(self, **params):
        self.params = self.DEFAULT | params

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Model:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**self.params).fit(X, y, sample_weight=w)
