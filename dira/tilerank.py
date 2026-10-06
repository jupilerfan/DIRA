# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Which tiles a capped tiled run maps next, from each tile's signature (e.g. the mean of its
embeddings): with no labels, tiles that cover every kind of landscape (greedy k-center); with
labels, mostly the tiles most likely to hold the rarest labeled classes (their nearest labeled
tiles' class mix), every EXPLORE-th the tile least like any picked so far. A class that covers
a small share of a large area is then found by looking where it looks like, not by chance."""

from __future__ import annotations

import numpy as np

DIMS = 64  # signatures are projected to at most this many dimensions
NEIGHBOURS = 10
EXPLORE = 4  # with labels, one pick in this many goes to the least alike tile, the rest by score


def rank(
    ids: list[str],
    vectors: np.ndarray,
    k: int,
    labeled: dict[str, dict[str, int]] | None = None,
    seed: int = 0,
) -> list[str]:
    """Up to `k` of `ids` (tiles with a signature row in `vectors`), best first. `labeled` maps
    tiles holding labels to their counts per class: those among `ids` steer the picks and are
    not picked."""
    pos = {t: i for i, t in enumerate(ids)}
    labeled = {t: c for t, c in (labeled or {}).items() if t in pos and sum(c.values())}
    cand = np.array([i for t, i in pos.items() if t not in labeled], dtype=np.int64)
    if not len(cand):
        return []
    X = _space(vectors, seed)
    sq = (X * X).sum(axis=1)
    near = np.full(len(X), np.inf, dtype=np.float32)  # squared distance to the nearest taken

    def take(i: int) -> None:
        np.minimum(near, sq - 2 * (X @ X[i]) + sq[i], out=near)

    for t in labeled:
        take(pos[t])
    score = _rare_score(X, sq, cand, labeled, pos) if labeled else None
    if score is not None and np.ptp(score) < 1e-9:  # the labels tell the candidates apart nowhere
        score = None
    order = cand[np.argsort(-score, kind="stable")] if score is not None else cand[:0]
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    taken = np.zeros(len(X), dtype=bool)
    nxt = 0  # the next tile in `order`
    while len(picked) < min(k, len(cand)):
        if nxt < len(order) and len(picked) % EXPLORE:  # the likeliest place for a rare class
            i, nxt = int(order[nxt]), nxt + 1
            if taken[i]:
                continue
        elif not picked and not labeled:  # nothing to go by yet: a random start
            i = int(rng.choice(cand))
        else:  # the tile least like anything picked or labeled
            free = cand[~taken[cand]]
            i = int(free[np.argmax(near[free])])
        taken[i] = True
        picked.append(i)
        take(i)
    return [ids[i] for i in picked]


def _space(vectors: np.ndarray, seed: int) -> np.ndarray:
    """Signatures standardised per dimension (a plane with no value counts as its mean) and
    projected to at most DIMS dimensions, in float32."""
    V = np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)
    mu = np.nan_to_num(np.nanmean(V, axis=0))
    sd = np.nan_to_num(np.nanstd(V, axis=0))
    sd[sd == 0] = 1.0
    if V.shape[1] > DIMS:  # the standardising folded into the projection
        R = np.random.default_rng(seed).standard_normal((V.shape[1], DIMS)).astype(np.float32)
        R /= np.sqrt(DIMS) * sd[:, None]
        return np.nan_to_num(V - mu) @ R
    return np.nan_to_num((V - mu) / sd)


def _rare_score(X, sq, cand, labeled: dict[str, dict[str, int]], pos: dict[str, int]):
    """Each candidate's expected share of the rare classes: its nearest labeled tiles' class
    mix, each class weighted by how few labels it has."""
    classes = sorted({c for counts in labeled.values() for c in counts})
    tiles = list(labeled)
    mix = np.array([[labeled[t].get(c, 0) for c in classes] for t in tiles], dtype=np.float64)
    total = mix.sum(axis=0)
    mix /= mix.sum(axis=1, keepdims=True)
    weight = 1.0 / (1.0 + total)
    weight /= weight.sum()
    L = np.array([pos[t] for t in tiles])
    kn = min(NEIGHBOURS, len(tiles))
    out = np.empty(len(cand))
    for a in range(0, len(cand), 65536):  # candidates x labeled tiles, a block at a time
        c = cand[a : a + 65536]
        d = sq[c][:, None] - 2 * (X[c] @ X[L].T) + sq[L][None]
        nearest = np.argpartition(d, kn - 1, axis=1)[:, :kn]
        out[a : a + 65536] = mix[nearest].mean(axis=1) @ weight
    return out
