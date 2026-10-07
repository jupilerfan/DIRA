# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Seed sampler: open new blocks and spread a batch evenly over them, before any map exists."""

from __future__ import annotations

from typing import Any

import numpy as np

from dira.project import Project
from dira.samplers.uncertainty import shares


def open_blocks(project: Project, k: int, rng: np.random.Generator) -> list[int]:
    """`k` blocks not yet active that hold a valid unit, held-out blocks excluded; recorded in the
    project's active_blocks."""
    active = set(project.meta["active_blocks"])
    pipeline = project.pipeline
    if project.tiled:  # blocks of the domain's tiles, fetched before the labelers read
        ds: Any = pipeline.dataset
        take = ds.random_blocks(
            k, rng, exclude=active | project.holdout, tiles=project.domain_tiles()
        )
        ds.prefetch(take)
    else:
        pool = [c for c in project.train_blocks if c not in active and len(pipeline.units_in(c))]
        take = [int(c) for c in rng.permutation(pool)[:k]]
    project.meta["active_blocks"] = sorted(active | set(take))
    project.save()
    return take


def sample_uniform(
    project: Project, blocks: list[int], n: int, rng: np.random.Generator
) -> list[int]:
    """n units spread evenly over the blocks (the first blocks get the remainder)."""
    out: list[int] = []
    for c, take in zip(blocks, shares(np.arange(len(blocks)), n, None)):
        out += [int(u) for u in rng.permutation(project.pipeline.units_in(c))[:take]]
    return out


def pick(project: Project) -> tuple[list[int], list[int]]:
    """(blocks opened, seed units): `seed_blocks` blocks and `batch_size` units spread over them."""
    k = project.k
    blocks = open_blocks(project, int(k["seed_blocks"]), project.rng(salt=0))
    units = sample_uniform(project, blocks, int(k["batch_size"]), project.rng(salt=3))
    return blocks, units
