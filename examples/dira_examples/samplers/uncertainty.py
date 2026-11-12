# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Uncertainty sampler: the least confident mapped places (1 - pmax) of every predicted class,
spaced."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dira import Sampler
from dira.samplers import Pick, SampleContext, open_rows, random_picks, scores, spacing


def shares(classes: np.ndarray, n: int, weights: np.ndarray | None) -> list[int]:
    """Integer shares of `n` over `classes` by largest remainder, ties to the first; even when
    `weights` is None."""
    w = np.ones(len(classes)) if weights is None else np.asarray(weights, float)[classes]
    if not w.sum() or n <= 0:
        return [0] * len(classes)
    exact = w * n / w.sum()
    take = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - take), kind="stable")[: n - int(take.sum())]:
        take[i] += 1
    return [int(t) for t in take]


def top_n(
    rows: np.ndarray,
    scores: np.ndarray,
    n: int,
    xy: np.ndarray | None = None,
    min_sep: float = 0.0,
    picked: list[int] | None = None,
) -> list[int]:
    """The `n` highest scorers. With `xy` and `min_sep` > 0, a row within `min_sep` of an
    earlier pick is skipped; `picked` (extended in place) carries the picks of earlier calls, so
    a batch assembled in several calls stays spaced as a whole."""
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf)
    order = np.argsort(-s)
    if picked is None:
        picked = []
    if not (min_sep > 0 and xy is not None):
        out = [int(u) for u in rows[order[:n]]]
        picked.extend(out)
        return out
    out: list[int] = []
    for i in order:
        if len(out) >= n:
            break
        u = int(rows[i])
        if picked and (np.hypot(*(xy[picked] - xy[u]).T) < min_sep).any():
            continue
        out.append(u)
        picked.append(u)
    return out


def top_n_per_class(
    rows: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    n: int,
    weights: np.ndarray | None = None,
    xy: np.ndarray | None = None,
    min_sep: float = 0.0,
    picked: list[int] | None = None,
) -> list[int]:
    """`n` rows split over the classes present in `classes` (the predicted class of each row),
    the top scorers of each; evenly, or by `weights` indexed by class. A class short of its share
    leaves the rest to the overall top scorers, so the batch is always `n` when the pool allows.
    `xy`, `min_sep` and `picked` pass to `top_n`, spacing the whole batch."""
    rows, scores, classes = (np.asarray(x) for x in (rows, scores, classes))
    present = np.unique(classes)
    picked = list(picked or [])
    out: list[int] = []
    for c, take in zip(present, shares(present, int(n), weights)):
        m = classes == c
        out += top_n(rows[m], scores[m], take, xy, min_sep, picked)
    if len(out) < n:
        rest = ~np.isin(rows, out)
        out += top_n(rows[rest], scores[rest], n - len(out), xy, min_sep, picked)
    return out


def with_spares(
    rows: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    n: int,
    xy: np.ndarray | None = None,
    min_sep: float = 0.0,
) -> list[int]:
    """`top_n_per_class` for `n`, then up to `n` more, spaced from them: the batch first, and
    spares for the places DIRA cannot use."""
    rows, scores, classes = (np.asarray(x) for x in (rows, scores, classes))
    first = top_n_per_class(rows, scores, classes, n, None, xy, min_sep)
    rest = ~np.isin(rows, first)
    spare = top_n_per_class(rows[rest], scores[rest], classes[rest], n, None, xy, min_sep, first)
    return first + spare


@dataclass
class UncertaintySampler(Sampler):
    """The least certain mapped places, split evenly over the predicted classes, `min_sep_m`
    apart (None: the run's `[advanced] min_sep_m`, 14 labeled squares by default)."""

    min_sep_m: float | None = None

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        if ctx.predicted_probs is None:  # no map yet: nothing to be uncertain about
            return random_picks(ctx, n)
        rows = open_rows(ctx)
        if not len(rows):
            return []
        xy, sep = spacing(ctx, self.min_sep_m)
        return [Pick(*ctx.places[r]) for r in with_spares(rows, *scores(ctx, rows), n, xy, sep)]
