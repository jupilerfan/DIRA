# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Seed sampler: spread the first batch over the tiles, one site per tile, before any map
exists."""

from __future__ import annotations

import numpy as np

from dira.project import Project
from dira.samplers.uncertainty import shares


def pick(project: Project) -> tuple[list[str], list[int]]:
    """(tiles drawn, seed units): `batch_size` units over as many random tiles with imagery,
    spread evenly when the batch outnumbers the tiles (the first tiles get the remainder)."""
    n = int(project.k["batch_size"])
    ds = project.pipeline.dataset
    drawn = ds.random_tiles(n, project.rng(salt=0), tiles=project.train_tiles)
    rng = project.rng(salt=3)
    units: list[int] = []
    for t, take in zip(drawn, shares(np.arange(len(drawn)), n, None)):
        units += [int(u) for u in rng.permutation(ds.units_of_tiles([t]))[:take]]
    return drawn, units
