# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Similarity sampler: the unlabeled units nearest to a defended label in feature space, among
those the map gives the model's wrong class. A label there corrects the model where it errs."""

from __future__ import annotations

import numpy as np

CHUNK = 16_384  # rows per distance block: the unit servers rank inside a labeler's process


def moments(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and std of `R`, ignoring NaN; a zero or undefined std becomes 1."""
    mu = np.nan_to_num(np.nanmean(R, axis=0), nan=0.0)
    sd = np.nan_to_num(np.nanstd(R, axis=0), nan=1.0)
    sd[sd == 0] = 1.0
    return mu, sd


def standardize(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """`X` centred and scaled in place; a NaN becomes the mean."""
    X -= mu
    np.nan_to_num(X, copy=False)
    X /= sd
    return X


def distances(F: np.ndarray, rows: np.ndarray, query: int, ref: np.ndarray) -> np.ndarray:
    """(len(rows),) distances from `query` to `rows` in feature space standardized on `ref`."""
    mu, sd = moments(np.asarray(F[ref], dtype=np.float32))
    q = standardize(np.array(F[int(query)], dtype=np.float32), mu, sd)
    out = np.empty(len(rows), dtype=np.float32)
    for i in range(0, len(rows), CHUNK):
        X = standardize(np.array(F[rows[i : i + CHUNK]], dtype=np.float32), mu, sd)
        X -= q
        np.square(X, out=X)
        out[i : i + CHUNK] = np.sqrt(X.sum(1))
    return out


def ranked(
    F: np.ndarray, cand: np.ndarray, query: int, ref: np.ndarray, k: int | None = None
) -> np.ndarray:
    """`cand` sorted from the nearest to the farthest from `query`; with `k`, only the `k`
    nearest, which is all a caller taking the first free one needs."""
    cand = np.asarray(cand, dtype=int)
    if not len(cand):
        return cand
    d = distances(F, cand, query, ref)
    if k is not None and k < len(cand):
        keep = np.argpartition(d, k)[:k]
        cand, d = cand[keep], d[keep]
    return cand[np.argsort(d, kind="stable")]
