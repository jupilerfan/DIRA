# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. After each training step the loop asks the pipeline's `Sampler`s, in
order, for the picks that fill the batch. A pick is a unit out of the candidates (valid,
unlabeled, not already queued) or a `Pick`: a unit or a quadtree sub-region, with a hint the
labeler reads. The built-ins are `JudgeSampler` (a VLM reviews the map and posts sub-region
tasks), `MistakeSampler` (labels the cross-validated model disputes) and `UncertaintySampler`
(the least certain units); `DiversitySampler` is the alternative fill."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from dira.domain import positions
from dira.quadtree import parse
from dira.samplers import uncertainty

if TYPE_CHECKING:
    import pandas as pd

    from dira.project import Project


@dataclass
class Pick:
    """One task for the next iteration. A unit, or with `unit=None` a sub-region (`path`, "" is
    the whole region) the labeler explores and pins a site in. `hint` is the task line of a
    sub-region pick; `kind` a `dira.memory.TASK_KINDS` entry; `meta` extra fields of its line."""

    kind: str
    unit: int | None = None
    path: str = ""
    hint: str = ""
    meta: dict = field(default_factory=dict)
    creator: str = "system"


@dataclass(kw_only=True)
class SampleContext:
    """What a sampler may look at when it picks the next sites."""

    # indexed by unit ids, `x[units]`: arrays over every unit, or on a tiled grid lookups
    # (`dira.domain`) that know the domain's units only
    map_class: Any  # (n_units,) predicted class per unit, -1 where there is no imagery or map
    uncertainty: Any  # (n_units,) 1 - max probability, NaN where there is no imagery or map
    features: Any  # (n_units, d) the encoder's features
    unit_xy: Any  # (n_units, 2) unit centres in metres, for spacing picks; None without
    min_sep_m: float  # least distance between two picks of one batch
    rng: np.random.Generator  # seeded per iteration: a deterministic sampler stays reproducible
    project: Project | None = None  # the run: its files, memory and agents; None in `check`
    labels: pd.DataFrame | None = None  # every label so far, dropped rows included
    queued: set[int] = field(default_factory=set)  # units with an open or claimed task


class Sampler(Protocol):
    def pick(self, ctx: SampleContext, candidates: np.ndarray, n: int) -> list[int] | list[Pick]:
        """Up to `n` picks. A bare unit must come from `candidates` and becomes a task of the
        optional `kind` attribute (default `uncertain`); a `Pick` names its own kind, unit or
        sub-region, hint and meta."""
        ...


class UncertaintySampler:
    """The least certain units, split evenly over the predicted classes, `min_sep_m` apart."""

    kind = "uncertain"

    def pick(self, ctx: SampleContext, candidates: np.ndarray, n: int) -> list[int]:
        c = np.asarray(candidates, dtype=int)
        return uncertainty.top_n_per_class(
            c, ctx.uncertainty[c], ctx.map_class[c], n, None, ctx.unit_xy, ctx.min_sep_m
        )


def default_samplers() -> list:
    from dira.samplers.judge import JudgeSampler  # here: both reach dira.core through the project
    from dira.samplers.mistake import MistakeSampler

    return [JudgeSampler(), MistakeSampler(), UncertaintySampler()]


def kind_of(sampler) -> str:
    return str(getattr(sampler, "kind", "uncertain"))


class Candidates:
    """The units a sampler may still pick: a sorted pool and which of it is free. It never
    holds an array over every unit, so it serves grids too large for one."""

    def __init__(self, pool: np.ndarray):
        self.pool = np.unique(np.asarray(pool, dtype=np.int64))
        self.free = np.ones(len(self.pool), dtype=bool)

    def drop(self, units) -> None:
        pos, hit = positions(self.pool, units)
        self.free[pos[hit]] = False

    def units(self) -> np.ndarray:
        return self.pool[self.free]

    def __contains__(self, unit) -> bool:
        pos, hit = positions(self.pool, [unit])
        return bool(hit[0] and self.free[pos[0]])


def fill(samplers, ctx: SampleContext, pool: np.ndarray, n: int) -> list[Pick]:
    """The batch: each sampler in turn is asked for the slots the ones before left. Bare units
    come out of `pool` minus the labeled and queued units and the earlier picks."""
    avail = Candidates(pool)
    if ctx.labels is not None:
        avail.drop(ctx.labels["unit"].to_numpy(dtype=np.int64))
    taken = set(ctx.queued)
    avail.drop(list(taken))
    picks: list[Pick] = []
    for s in samplers:
        if len(picks) == n:
            break
        cand = avail.units()
        new = sanitize(s.pick(ctx, cand, n - len(picks)), avail, taken, n - len(picks), kind_of(s))
        avail.drop([p.unit for p in new if p.unit is not None])
        picks += new
    return picks


def sanitize(
    picks, avail: np.ndarray | Candidates, taken: set[int], n: int, kind: str = "uncertain"
) -> list[Pick]:
    """What the loop accepts from a sampler: the first `n` picks. A bare unit must be a candidate
    (`avail`, a mask over the units); no unit may be in `taken` (queued, or picked already: the
    set grows with the accepted picks); a sub-region pick needs a hint and a quadtree path.
    Anything else is the sampler's error, raised so it is fixed, not hidden."""
    out: list[Pick] = []
    for p in picks:
        if len(out) == n:
            break
        if not isinstance(p, Pick):
            u = int(p)
            if isinstance(avail, Candidates):
                ok = u in avail
            else:
                ok = 0 <= u < len(avail) and bool(avail[u])
            if not ok:
                raise ValueError(f"the sampler picked unit {u}, which is not a candidate")
            p = Pick(kind, unit=u)
        if p.unit is None:
            if not p.hint:
                raise ValueError("the sampler picked a sub-region without a hint")
            parse(p.path)
        else:
            if p.unit in taken:
                raise ValueError(f"the sampler picked unit {p.unit}, which is already taken")
            taken.add(int(p.unit))
        out.append(p)
    return out
