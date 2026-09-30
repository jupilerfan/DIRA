# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Seed sampler: open new cells and spread a batch evenly over them, before any map exists."""

from __future__ import annotations

from typing import Any

import numpy as np

from dira.project import Project
from dira.samplers.uncertainty import shares


def open_cells(project: Project, k: int, rng: np.random.Generator) -> list[int]:
    """`k` cells not yet active that hold a valid unit, held-out cells excluded; recorded in the
    project's active_cells."""
    active = set(project.meta["active_cells"])
    pipeline = project.pipeline
    if project.tiled:  # cells of the domain's tiles, fetched before the labelers read
        ds: Any = pipeline.dataset
        take = ds.random_cells(
            k, rng, exclude=active | project.holdout, tiles=project.domain_tiles()
        )
        ds.prefetch(take)
    else:
        pool = [c for c in project.train_cells if c not in active and len(pipeline.units_in(c))]
        take = [int(c) for c in rng.permutation(pool)[:k]]
    project.meta["active_cells"] = sorted(active | set(take))
    project.save()
    return take


def sample_uniform(
    project: Project, cells: list[int], n: int, rng: np.random.Generator
) -> list[int]:
    """n units spread evenly over the cells (the first cells get the remainder)."""
    out: list[int] = []
    for c, take in zip(cells, shares(np.arange(len(cells)), n, None)):
        out += [int(u) for u in rng.permutation(project.pipeline.units_in(c))[:take]]
    return out


def pick(project: Project) -> tuple[list[int], list[int]]:
    """(cells opened, seed units): `seed_cells` cells and `batch_size` units spread over them."""
    k = project.k
    cells = open_cells(project, int(k["seed_cells"]), project.rng(salt=0))
    units = sample_uniform(project, cells, int(k["batch_size"]), project.rng(salt=3))
    return cells, units
