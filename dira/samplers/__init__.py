# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. After each training step the loop asks the pipeline's `Sampler`s, in
order, for the places that fill the batch. A sampler returns `Pick`s, best first: a unit to label
(`location`), or an area to search (`path`), with `meta` for the task line. DIRA keeps the first
picks it can use until the batch is full: a unit with imagery, outside held-out blocks, not
queued, not picked already, and unlabeled unless the pick asks for a review (`meta["review"]`).
Every task names the sampler that posted it. The built-ins are `JudgeSampler` (a VLM reviews the
map and posts areas to search), `MistakeSampler` (reviews of labels the cross-validated model
disputes) and `UncertaintySampler` (the least certain units); `DiversitySampler` is the
alternative last sampler."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from dira.domain import UnitMap, positions
from dira.quadtree import parse
from dira.samplers import uncertainty

if TYPE_CHECKING:
    import pandas as pd

    from dira.project import Project


@dataclass
class Pick:
    """One task for the next iteration: a unit to label (`location`, the row of
    `predicted_probs` and `features`), or with no location an area to search (`path`, quadrant
    digits such as "2/4"; "" is the whole region). `meta` holds the task line's extra fields:
    `hint` is the line an area task needs, and `review: True` asks for a review of the label
    at the location instead of a new one."""

    location: int | None = None
    path: str = ""
    meta: dict = field(default_factory=dict)


@dataclass(kw_only=True)
class SampleContext:
    """What a sampler sees. The arrays are indexed by unit, `x[units]`: over every unit, or on a
    tiled grid lookups (`dira.domain`) that know the domain's units only."""

    predicted_probs: Any  # (n_units, n_classes) the model's probabilities; NaN where unmapped
    features: Any  # (n_units, d) the encoder's features
    rng: np.random.Generator  # seeded per iteration: a deterministic sampler stays reproducible
    labels: pd.DataFrame  # every label so far, dropped rows included; empty before the first
    project: Project | None = None  # the whole run: config, dataset, memory, agents; None in check


class Sampler(Protocol):
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        """Places to label next, best first. Return `n` or more: DIRA keeps the first `n` it
        can use."""
        ...


def mapped_units(ctx: SampleContext) -> np.ndarray:
    """The units with a prediction: every unit with imagery, or on a tiled grid the domain's."""
    P = ctx.predicted_probs
    if isinstance(P, UnitMap):
        return P.units[np.isfinite(np.asarray(P.values[:, 0], dtype=np.float32))]
    return np.flatnonzero(np.isfinite(np.asarray(P[:, 0], dtype=np.float32)))


def labeled_units(ctx: SampleContext) -> np.ndarray:
    """Every unit that holds a label, dropped rows included."""
    if not len(ctx.labels):
        return np.zeros(0, dtype=np.int64)
    return np.unique(ctx.labels["unit"].to_numpy(dtype=np.int64))


def open_units(ctx: SampleContext) -> np.ndarray:
    """The mapped units a new task can go to: unlabeled, and with the run at hand also among
    the run's candidates (imagery, outside held-out blocks) and not queued; before any map, every
    candidate. DIRA checks again after `pick`."""
    units = mapped_units(ctx)
    drop = labeled_units(ctx)
    p = ctx.project
    if p is not None:
        pool = np.asarray(p.candidates(), dtype=np.int64)
        units = np.intersect1d(units, pool) if len(units) else pool  # no map yet: anywhere
        drop = np.union1d(drop, sorted(p.memory().live_units()))
    return units[~np.isin(units, drop)]


def scores(ctx: SampleContext, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(uncertainty, predicted class) of `units`: 1 - the top probability, and its class."""
    P = np.asarray(ctx.predicted_probs[units], dtype=np.float32).reshape(len(units), -1)
    return 1.0 - P.max(1), P.argmax(1)


def spacing(ctx: SampleContext, min_sep_m: float | None) -> tuple[Any, float]:
    """(unit centres, least distance) for spacing a batch: `min_sep_m`, else the run's
    `[advanced] min_sep_m`; no spacing without the run."""
    p = ctx.project
    if p is None or p.pipeline.unit_xy is None:
        return None, 0.0
    sep = p.k.get("min_sep_m") if min_sep_m is None else min_sep_m
    return p.pipeline.unit_xy, float(sep or 0.0)


@dataclass
class UncertaintySampler:
    """The least certain units, split evenly over the predicted classes, `min_sep_m` apart
    (None: the run's `[advanced] min_sep_m`, 14 units by default)."""

    min_sep_m: float | None = None

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        units = open_units(ctx)
        if not len(units):
            return []
        xy, sep = spacing(ctx, self.min_sep_m)
        return [Pick(u) for u in uncertainty.with_spares(units, *scores(ctx, units), n, xy, sep)]


def default_samplers() -> list:
    from dira.samplers.judge import JudgeSampler  # here: both reach dira.core through the project
    from dira.samplers.mistake import MistakeSampler

    return [JudgeSampler(), MistakeSampler(), UncertaintySampler()]


def name_of(sampler) -> str:
    """How tasks name the sampler that posted them."""
    return type(sampler).__name__


def require_signature(sampler) -> None:
    """A sampler written for the old `pick(ctx, candidates, n)` fails here, naming the fix."""
    params = list(inspect.signature(sampler.pick).parameters)
    if "candidates" in params:
        raise TypeError(
            f"{name_of(sampler)}.pick({', '.join(params)}) has the old signature. Use "
            "pick(ctx, n) and return Pick(location=unit) items, best first; DIRA skips the "
            "units it cannot use."
        )


class Pool:
    """Units in a sorted pool and which of them are still free. It never holds an array over
    every unit, so it serves grids too large for one."""

    def __init__(self, pool: np.ndarray):
        self.pool = np.unique(np.asarray(pool, dtype=np.int64))
        self.free = np.ones(len(self.pool), dtype=bool)

    def drop(self, units) -> None:
        pos, hit = positions(self.pool, units)
        self.free[pos[hit]] = False

    def __contains__(self, unit) -> bool:
        pos, hit = positions(self.pool, [unit])
        return bool(hit[0] and self.free[pos[0]])


def fill(
    samplers, ctx: SampleContext, pool: np.ndarray, n: int, queued=(), spare: int = 0
) -> list[tuple[str, Pick]]:
    """The batch as (sampler name, pick): each sampler in turn is asked for the slots the ones
    before left, and DIRA keeps the first of its picks it can use. A unit pick needs a unit of
    `pool` that is not queued and not picked already, and unlabeled unless `meta["review"]`
    asks for a review of its label. An area pick needs a quadtree path and a `hint`. The last
    sampler fills up to `spare` more after the batch: entries past `n` are not the batch."""
    labeled = {int(u) for u in labeled_units(ctx)}
    taken = {int(u) for u in queued}
    new = Pool(pool)
    new.drop(sorted(labeled | taken))
    out: list[tuple[str, Pick]] = []
    for i, s in enumerate(samplers):
        limit = n + (spare if i == len(samplers) - 1 else 0)
        if len(out) >= limit:
            continue
        require_signature(s)
        name = name_of(s)
        for p in s.pick(ctx, limit - len(out)):
            if len(out) >= limit:
                break
            if not isinstance(p, Pick):
                raise TypeError(f"{name}.pick returned {type(p).__name__}; return Pick items")
            if p.location is None:
                if not p.meta.get("hint"):
                    raise ValueError(f"{name} picked an area without a hint (meta['hint'])")
                parse(p.path)
            else:
                u = int(p.location)
                ok = u in labeled if p.meta.get("review") else u in new
                if not ok or u in taken:
                    continue
                taken.add(u)
                new.drop([u])
            out.append((name, p))
    return out
