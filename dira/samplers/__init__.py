# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. The batch fill asks one `Sampler` for `n` units out of the candidates
(valid, unlabeled, not already queued); `UncertaintySampler` is the default, `DiversitySampler`
the built-in alternative, and a pipeline may bring its own. The judge's explore tasks and the
mistake reviews are the other two mechanisms and are fixed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dira.samplers import uncertainty


@dataclass(kw_only=True)
class SampleContext:
    """What a sampler may look at when it picks the next sites."""

    map_class: np.ndarray  # (n_units,) predicted class per unit, -1 where there is no imagery
    uncertainty: np.ndarray  # (n_units,) 1 - max probability, NaN where there is no imagery
    features: np.ndarray  # (n_units, d) the encoder's features
    unit_xy: np.ndarray | None  # (n_units, 2) unit centres in metres, for spacing picks
    min_sep_m: float  # least distance between two picks of one batch
    rng: np.random.Generator  # seeded per iteration: a deterministic sampler stays reproducible


class Sampler(Protocol):
    def pick(self, ctx: SampleContext, candidates: np.ndarray, n: int) -> list[int]:
        """Up to `n` distinct units out of `candidates`, the ones most worth a label. An
        optional `kind` attribute (a `dira.memory.TASK_KINDS` entry, default `uncertain`) names
        the task records the picks become."""
        ...


class UncertaintySampler:
    """The least certain units, split evenly over the predicted classes, `min_sep_m` apart."""

    kind = "uncertain"

    def pick(self, ctx: SampleContext, candidates: np.ndarray, n: int) -> list[int]:
        c = np.asarray(candidates, dtype=int)
        return uncertainty.top_n_per_class(
            c, ctx.uncertainty[c], ctx.map_class[c], n, None, ctx.unit_xy, ctx.min_sep_m
        )


def sanitize(picks, candidates: np.ndarray, n: int) -> list[int]:
    """What the loop accepts from a sampler: the first `n` picks, which must be distinct
    candidate units; anything else is the sampler's error, raised so it is fixed, not hidden."""
    pool = set(np.asarray(candidates, dtype=int).tolist())
    out: list[int] = []
    for u in picks:
        if len(out) == n:
            break
        u = int(u)
        if u not in pool:
            raise ValueError(f"the sampler picked unit {u}, which is not a candidate")
        if u in out:
            raise ValueError(f"the sampler picked unit {u} twice")
        out.append(u)
    return out
