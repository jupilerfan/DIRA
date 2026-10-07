# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The fitted model and the despeckle filter, with numpy alone: what a pickled model needs to
predict, on a cluster node as in the loop."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CHUNK = 200_000
NEIGHBOURS = [0, 1, 2, 3, 5, 6, 7, 8]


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


def lone_fix(pad: np.ndarray, k: int) -> np.ndarray:
    """The inner (..., H, W) of class grids padded by one on the last two axes: a unit none of
    whose eight neighbours shares its class takes their most common class; -1 (no imagery)
    never votes, never changes, and a unit with no mapped neighbour stays."""
    g = pad[..., 1:-1, 1:-1]
    nb = sliding_window_view(pad, (3, 3), axis=(-2, -1))
    nb = nb.reshape(g.shape + (9,))[..., NEIGHBOURS]
    votes = (nb[..., None] == np.arange(k)).sum(-2)
    lone = (nb != g[..., None]).all(-1) & (votes.sum(-1) > 0) & (g >= 0)
    return np.where(lone, votes.argmax(-1), g)


def despeckle_3x3(map_class: np.ndarray, side: int) -> np.ndarray:
    g = np.asarray(map_class).reshape(side, side).astype(int)
    out = lone_fix(np.pad(g, 1, constant_values=-1), int(g.max()) + 1)
    return out.reshape(-1).astype(map_class.dtype)


def despeckle_blocks(
    units: np.ndarray, classes: np.ndarray, side: int, block_units: int, chunk: int = 4096
) -> np.ndarray:
    """`despeckle_3x3` of a map known only at `units` (sorted): units elsewhere count as -1, so
    over every block of the grid it is the same filter."""
    from dira.domain import UnitMap, positions

    units = np.asarray(units, dtype=np.int64)
    out = np.asarray(classes).copy()
    if not len(units):
        return out
    k = max(int(out.max()) + 1, 1)
    lookup = UnitMap(units, out.copy(), -1)
    bu, blocks_side = int(block_units), int(side) // int(block_units)
    rows, cols = np.divmod(units, side)
    blocks = np.unique((rows // bu) * blocks_side + cols // bu)
    ring = np.arange(-1, bu + 1)
    for i in range(0, len(blocks), chunk):
        br, bc = np.divmod(blocks[i : i + chunk], blocks_side)
        r = (br * bu)[:, None, None] + ring[None, :, None]
        c = (bc * bu)[:, None, None] + ring[None, None, :]
        inside = (r >= 0) & (r < side) & (c >= 0) & (c < side)
        ids = np.where(inside, r * side + c, -1)
        grid = np.where(inside, lookup[ids], -1).astype(int)
        fixed = lone_fix(grid, k)
        pos, hit = positions(units, ids[:, 1:-1, 1:-1])
        out[pos[hit]] = fixed.ravel()[hit]
    return out
