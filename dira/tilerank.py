# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Which tiles a capped tiled run maps next: under the cap, new tiles fill the free seats; at
the cap, the SWAP share of the mapped tiles with the lowest class entropy in the last map gives
way to new tiles. A tile that leaves does not come back."""

from __future__ import annotations

import numpy as np

SWAP = 0.10  # at the cap, this share of the map gives way to new tiles each iteration


def entropy(counts: dict[str, list[int]], k: int) -> dict[str, float]:
    """Per tile, the entropy of its class shares over all `k` classes, over ln k: 0 to 1."""
    ids = list(counts)
    C = np.array([counts[t] for t in ids], dtype=np.float64).reshape(len(ids), k)
    P = C / np.maximum(C.sum(1, keepdims=True), 1)
    H = -(P * np.log(np.where(P > 0, P, 1))).sum(1)
    return dict(zip(ids, (H / np.log(max(k, 2))).tolist()))


def next_tiles(last: list[str], H: dict[str, float], new: list[str], cap: int) -> list[str]:
    """The tiles to map: `last` (the last map's tiles) and `new` (never mapped, in the order to
    take them), at most `cap`; with no entropy `H` (no last map, or an empty one), nothing
    leaves."""
    if len(last) < cap or not H:
        return (last + new)[:cap]
    n = min(max(int(SWAP * len(last)), 1), len(new))
    keep = sorted(last, key=lambda t: -H.get(t, 0.0))[: cap - n]
    return keep + new[:n]
