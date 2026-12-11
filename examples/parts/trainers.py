# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
from shapely import contains_xy
from shapely.ops import transform

from dira import Box, Trainer
from dira.layout import transformer

POLYGON_PIXELS = 64


class Forest:
    def __init__(self, clf, present: np.ndarray, medians: np.ndarray, k: int):
        self.clf, self.present, self.medians, self.k = clf, present, medians, k

    def predict_proba(self, F: np.ndarray) -> np.ndarray:
        F = np.asarray(F, dtype=np.float32)
        out = np.zeros((len(F), self.k), dtype=np.float32)
        if not len(self.present):
            return out + 1.0 / self.k
        F = np.where(np.isnan(F), self.medians, F)
        if self.clf is None:
            out[:, self.present[0]] = 1.0
        elif len(F):
            out[:, self.present] = self.clf.predict_proba(F)
        return out


def label_rows(labels, encoder, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    lay = encoder.layout
    to_map = transformer("EPSG:4326", lay.crs).transform
    at: dict[int, tuple[np.ndarray, int]] = {}
    for geom, code in zip(labels["geometry"], labels["code"]):
        if geom.geom_type == "Point":
            flat = int(lay.pixels(geom.x, geom.y)[0])
            if flat >= 0:
                r, c = divmod(flat, lay.width)
                at[flat] = (np.asarray(encoder.encode(r, c, 1, 1), np.float32)[0], int(code))
            continue
        g = transform(to_map, geom)
        r0, c0, r1, c1 = lay.span(Box(lay.crs, g.bounds))
        if r1 <= r0 or c1 <= c0:
            continue
        rows, cols = np.mgrid[r0:r1, c0:c1]
        xs, ys = lay.transform * (cols.ravel() + 0.5, rows.ravel() + 0.5)
        inside = np.flatnonzero(contains_xy(g, xs, ys))
        if len(inside) > POLYGON_PIXELS:
            inside = rng.choice(inside, POLYGON_PIXELS, replace=False)
        F = np.asarray(encoder.encode(r0, c0, r1 - r0, c1 - c0), np.float32)
        flats = rows.ravel() * lay.width + cols.ravel()
        for i in inside.tolist():
            at[int(flats[i])] = (F[i], int(code))
    if not at:
        return np.zeros((0, 0), np.float32), np.zeros(0, int)
    X, y = zip(*at.values())
    return np.stack(X), np.array(y)


class RandomForestTrainer(Trainer):
    DEFAULT = dict(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )

    def __init__(self, classes: list[str], **params):
        self.k = len(classes)
        self.params = self.DEFAULT | params

    def fit(self, labels, encoder):
        from sklearn.ensemble import RandomForestClassifier

        X, y = label_rows(labels, encoder, np.random.default_rng(0))
        ok = ~np.isnan(X).all(1) if len(y) else np.zeros(0, bool)
        X, y = X[ok], y[ok]
        if not len(y):
            return Forest(None, np.zeros(0, dtype=int), np.zeros(0, dtype=np.float32), self.k)
        medians = np.nan_to_num(np.nanmedian(X, axis=0), nan=0.0).astype(np.float32)
        X = np.where(np.isnan(X), medians, X)
        present = np.unique(y)
        if len(present) == 1:
            return Forest(None, present, medians, self.k)
        clf = RandomForestClassifier(**self.params).fit(X, np.searchsorted(present, y))
        return Forest(clf, present, medians, self.k)
