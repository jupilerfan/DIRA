# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. After each training step the loop asks the pipeline's `Sampler`s, in
order, for the places that fill the batch. A sampler returns `Pick`s, best first: a unit to label
(`location`), or an area to search (`path`), with `meta` for the task line. DIRA keeps the first
picks it can use until the batch is full: a unit with imagery, outside held-out tiles, not
queued, not picked already, and unlabeled unless the pick asks for a review (`meta["review"]`).
Every task names the sampler that posted it."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from dira.domain import UnitMap, positions
from dira.quadtree import parse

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


class Sampler(ABC):
    """
    Provide `pick(ctx, n) -> list[Pick]`: places to label next, best first. Return `n` or more;
    DIRA keeps the first `n` it can use and skips the rest: a unit without imagery, in a held-out
    tile, already queued or picked, or already labeled (unless the pick asks for a review).

    A `dira.Pick` is one task:

    - `location`: a unit id, the row of `ctx.predicted_probs` and `ctx.features`, to label there.
    - `path`: with no location, an area to search, as quadrant digits from the whole region
      (1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right; `"2/4"`; `""` is the whole region).
      The labeler zooms in and pins one unit with `claim_task`.
    - `meta`: extra fields of the task line. An area needs `meta["hint"]`, the sentence the labeler
      reads; `meta["review"] = True` asks the labeler to review the label at the location.

    Every task names the sampler that posted it (its class name).

    The `ctx` argument is a `dira.SampleContext` with `predicted_probs` (`(n_units, n_classes)`,
    NaN where nothing is mapped: argmax is the class, 1 minus the max the uncertainty), `features`,
    `rng` (seeded for each iteration), `labels` (every label so far, one row each: `unit`, `label`,
    `confidence`, `reason`, `iteration`, ...), and `project`: the whole run, for anything else
    (config `project.k`, the dataset `project.pipeline.dataset`, memory, files). `project` is `None`
    inside `check`, where a sampler that needs it returns nothing. Put a sampler's own settings,
    such as a minimum distance, in its constructor. `dira.samplers.open_units(ctx)` lists the mapped
    units a new task can go to.

    ```python
    from dira import Pick, Sampler
    from dira.samplers import open_units


    class Spread(Sampler):
        def pick(self, ctx, n):
            units = open_units(ctx)
            return [Pick(int(u)) for u in ctx.rng.permutation(units)[: 2 * n]]
    ```

    `Pipeline.samplers` is a list. After each training step the loop asks each sampler in order for
    the batch slots that remain. A sampler can also use:

    - `seeds = True` on the sampler: the first iteration's batch is its picks instead of DIRA's
      random seed sites (one per tile), e.g. a fixed list of sites to label. Its `ctx` then has
      no map yet: `predicted_probs` and `features` are None.
    - `dira.judge.picks(ctx.project, n)`, from a sampler with `judge = True`: once per epoch
      (`[project] iters_per_epoch`; 0 never) a judge agent scores views of the map and returns up
      to three areas to recheck, each with a hint.
    - `ctx.project.it_dir() / "oof.parquet"`: the out-of-fold predictions of the labeled units
      (`unit`, `label`, `predicted`, `confidence`).
    """

    @abstractmethod
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]: ...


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
    the run's candidates (imagery, outside held-out tiles) and not queued; before any map, every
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


def name_of(sampler) -> str:
    """How tasks name the sampler that posted them."""
    return type(sampler).__name__


def judging(samplers) -> list[str]:
    """The names of the samplers that run the judge (`judge = True`)."""
    return [name_of(s) for s in samplers if getattr(s, "judge", False)]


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
    samplers,
    ctx: SampleContext,
    pool: np.ndarray,
    n: int,
    queued=(),
    spare: int = 0,
    returned: dict[str, int] | None = None,
) -> list[tuple[str, Pick]]:
    """The batch as (sampler name, pick): each sampler in turn is asked for the slots the ones
    before left, and DIRA keeps the first of its picks it can use. A unit pick needs a unit of
    `pool` that is not queued and not picked already, and unlabeled unless `meta["review"]`
    asks for a review of its label. An area pick needs a quadtree path and a `hint`. The last
    sampler fills up to `spare` more after the batch: entries past `n` are not the batch.
    `returned`, if given, gets how many picks each sampler that was asked returned."""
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
        picks = list(s.pick(ctx, limit - len(out)))
        if returned is not None:
            returned[name] = len(picks)
        for p in picks:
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
