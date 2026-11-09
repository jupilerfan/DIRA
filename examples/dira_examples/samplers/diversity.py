# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Diversity sampler: k-means over a random sample of the open mapped places in standardized
feature space, `k` chosen by silhouette between the batch size and `k_max`, and the place
nearest each cluster's centre labeled, so a batch spans the imagery's kinds rather than its most
uncertain pixels. Off by default: put `DiversitySampler()` in place of `UncertaintySampler()` in
`dira/pipeline.py`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from dira import Sampler
from dira_examples.samplers.uncertainty import with_spares

if TYPE_CHECKING:
    from dira.samplers import Pick, SampleContext

K_SELECT = 1024  # rows the silhouette sweep runs on; the final fit uses the whole sample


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


@dataclass
class DiversitySampler(Sampler):
    sample: int = 4096  # open places drawn at random and clustered
    k_max: int = 24  # largest k tried; the smallest is the batch size
    min_sep_m: float | None = None  # None: the run's [advanced] min_sep_m

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        import dira.samplers as samplers  # here: the package imports this module lazily

        if ctx.predicted_probs is None:  # no map, no features: nothing to cluster
            return samplers.random_picks(ctx, n)
        c = samplers.open_rows(ctx)
        if not len(c):
            return []
        S = np.sort(ctx.rng.choice(c, min(self.sample, len(c)), replace=False))  # memmap order
        X = np.asarray(ctx.features[S], dtype=np.float32)
        keep = ~np.isnan(X).all(1)
        S, X = S[keep], X[keep]
        km = self._cluster(standardize(X, *moments(X)), n, ctx.rng) if len(X) >= 3 else None
        if km is None:  # nothing to cluster: the default policy
            score, group = samplers.scores(ctx, S)
        else:
            X -= km.cluster_centers_[km.labels_]
            score, group = -np.linalg.norm(X, axis=1), km.labels_
        xy, sep = samplers.spacing(ctx, self.min_sep_m)
        return [samplers.Pick(*ctx.places[r]) for r in with_spares(S, score, group, n, xy, sep)]

    def _cluster(self, X: np.ndarray, n: int, rng: np.random.Generator):
        """K-means on `X` at the silhouette-best k in [n, k_max]; None if X has no clusters."""
        from sklearn.cluster import KMeans
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.metrics import pairwise_distances, silhouette_score

        seed = int(rng.integers(2**31 - 1))
        Xs = X[rng.choice(len(X), min(K_SELECT, len(X)), replace=False)]
        D = pairwise_distances(Xs)
        k_hi = min(self.k_max, len(Xs) - 1)
        best, best_s = None, -np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for k in range(min(max(2, n), k_hi), k_hi + 1):
                km = KMeans(k, n_init=1, random_state=seed).fit(Xs)
                if len(np.unique(km.labels_)) < 2:
                    continue
                s = silhouette_score(D, km.labels_, metric="precomputed")
                if s > best_s:
                    best, best_s = km, s
            if best is None:
                return None
            init = best.cluster_centers_
            return KMeans(best.n_clusters, init=init, n_init=1, random_state=seed).fit(X)
