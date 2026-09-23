# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The next batch's fill: the sampler's picks among the valid unlabeled units, after the slots
the judge's explore tasks and the mistake tasks already hold.

`min_sep_m` keeps every two picks of a batch at least that far apart (200 m by default: the
replay of eight runs on 2026-09-14 showed it lifts the classes a batch covers with little loss
of rare-class hits, where a softened draw only lost them)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dira.project import Project
from dira.samplers import SampleContext, sanitize, seed


@dataclass
class Batch:
    new_cells: list[int]  # cells opened for the next iteration
    uncertain: list[int]
    min_sep_m: float
    map_class: np.ndarray  # the despeckled map the picks were drawn from

    @property
    def sites(self) -> list[int]:
        return sorted(set(self.uncertain))


def next_batch(project: Project, labels: pd.DataFrame, queued, n_reserved: int) -> Batch:
    """Fill iteration `t + 1`'s batch to `batch_size` from the current map. `queued` are units
    that already carry an open or claimed task, `n_reserved` the slots those tasks take. Opens
    `new_cells_per_iter` cells as a side effect."""
    pipeline, k = project.pipeline, project.k
    it = project.it_dir()
    map_class = np.load(it / "map_class.npy")
    unc = np.load(it / "uncertainty.npy")
    labeled = labels["unit"].to_numpy(dtype=int)
    taken = np.concatenate([labeled, np.asarray(list(queued), dtype=int)])
    sep = float(k["min_sep_m"]) if pipeline.unit_xy is not None else 0.0
    remaining = max(int(k["batch_size"]) - int(n_reserved), 0)
    new_cells = seed.open_cells(project, int(k["new_cells_per_iter"]), project.rng(salt=2))
    # every valid unlabeled unit outside the held-out cells
    cand = np.setdiff1d(pipeline.units_in(project.train_cells), taken)
    picks: list[int] = []
    if remaining > 0:
        ctx = SampleContext(
            map_class=map_class,
            uncertainty=unc,
            features=project.features(),
            unit_xy=pipeline.unit_xy,
            min_sep_m=sep,
            rng=project.rng(salt=4),
        )
        picks = sanitize(pipeline.sampler.pick(ctx, cand, remaining), cand, remaining)
    return Batch(new_cells, picks, sep, map_class)
