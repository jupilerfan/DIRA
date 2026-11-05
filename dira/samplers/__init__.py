# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. The loop asks the pipeline's `Sampler`s, in order, for the places that
fill the batch: `first` before any map, `pick` after each training step. A sampler returns
`Pick`s, best first: a unit to label (`location`) or a region to search (`path`), each with an
optional `hint`. DIRA keeps the first picks it can use until the batch is full: a unit with
imagery, not queued and not picked already. Every task names the sampler that posted it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dira.domain import UnitMap, positions
from dira.quadtree import parse

if TYPE_CHECKING:
    import pandas as pd

    from dira.project import Project


@dataclass
class Pick:
    """One label task for the next iteration: a unit (`location`, the row of `predicted_probs`
    and `features`), or with no location a region to search (`path`, quadrant digits such as
    "2/4"; "" is the whole region), where the labeler pins one unit. `hint` is an optional line
    on what to look for."""

    location: int | None = None
    path: str = ""
    hint: str = ""


@dataclass(kw_only=True)
class SampleContext:
    """What a sampler sees. The arrays are indexed by unit, `x[units]`: over every unit, or on a
    tiled grid lookups (`dira.domain`) that know the domain's units only. Before the first map
    `predicted_probs` and `features` are None."""

    predicted_probs: Any  # (n_units, n_classes) the model's probabilities; NaN where unmapped
    features: Any  # (n_units, d) the encoder's features
    rng: np.random.Generator  # seeded per iteration: a deterministic sampler stays reproducible
    labels: pd.DataFrame  # every label so far, older labels of a unit included (`dropped`)
    project: Project | None = None  # the whole run: config, dataset, memory, agents; None in check

    def ask(self, prompt: str, schema: dict, image=None) -> dict | None:
        """One agent job on the run's coding CLI: `prompt` (with an optional `image` path), an
        answer shaped by the JSON `schema`. The parsed answer, or None when the job failed or
        there is no run (inside `check`)."""
        p = self.project
        if p is None:
            return None
        return p.ask(prompt, schema, image)

    @property
    def capabilities(self) -> tuple[str, ...]:
        return () if self.project is None else self.project.capabilities("sampler")


class Sampler(ABC):
    """
    Provide `pick(ctx, n) -> list[Pick]`: places to label next, best first. Return `n` or more;
    DIRA keeps the first `n` it can use and skips the rest: a unit without imagery, already
    queued or already picked.

    A `dira.Pick` is one label task:

    - `location`: a unit id, the row of `ctx.predicted_probs` and `ctx.features`, to label there.
      In a mapping run, a unit that has labels can be picked again; its labeler sees the earlier
      labels, and the newest label wins. A run without a map skips units that already have labels.
    - `path`: with no location, a region to search, as quadrant digits from the whole region
      (1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right; `"2/4"`; `""` is the whole region).
      The labeler zooms in and pins one unit with `pin`.
    - `hint`: optional, the line the labeler reads on what to look for.

    Every task names the sampler that posted it (its class name).

    The `ctx` argument is a `dira.SampleContext` with `predicted_probs` (`(n_units, n_classes)`,
    NaN where nothing is mapped: argmax is the class, 1 minus the max the uncertainty), `features`,
    `rng` (seeded for each iteration), `labels` (every label so far, one row each: `unit`, `label`,
    `confidence`, `reason`, `iteration`, `dropped` for a unit's older labels, ...), and `project`:
    the whole run, for anything else (config `project.k`, the dataset `project.pipeline.dataset`,
    the trainer `project.pipeline.trainer`, memory, files). `ctx.ask(prompt, schema, image)` runs
    one agent job on the run's CLI, for a sampler that needs a VLM; `ctx.capabilities` lists what
    that job may do (`"web"`, from `[sampler] capabilities`), for its prompt. `project` is `None`
    inside `check`, where a sampler that needs it returns nothing. Put a sampler's own settings,
    such as a minimum distance, in its constructor. `dira.samplers.open_units(ctx)` lists the
    unlabeled units a new task can go to.

    ```python
    from dira import Pick, Sampler
    from dira.samplers import open_units


    class Spread(Sampler):
        def pick(self, ctx, n):
            units = open_units(ctx)
            return [Pick(int(u)) for u in ctx.rng.permutation(units)[: 2 * n]]
    ```

    `Pipeline.samplers` is a list. The loop asks each sampler in order for the batch slots that
    remain. When there is no map, before the first one and in every iteration of a run without
    a trainer, it calls `first(ctx, n)` instead of `pick`, with `predicted_probs` and `features`
    None: the default picks random units with imagery. Override it for another first batch.
    `dira.samplers.Sites` picks a fixed list of places. A run stops when its samplers return no
    pick and no task is open.
    """

    @abstractmethod
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]: ...

    def first(self, ctx: SampleContext, n: int) -> list[Pick]:
        """Before any map: `n` random units with imagery."""
        units = open_units(ctx)
        return [Pick(int(u)) for u in ctx.rng.permutation(units)[:n]]


def mapped_units(ctx: SampleContext) -> np.ndarray:
    """The units with a prediction: every unit with imagery, or on a tiled grid the domain's;
    none before any map."""
    P = ctx.predicted_probs
    if P is None:
        return np.zeros(0, dtype=np.int64)
    if isinstance(P, UnitMap):
        return P.units[np.isfinite(np.asarray(P.values[:, 0], dtype=np.float32))]
    return np.flatnonzero(np.isfinite(np.asarray(P[:, 0], dtype=np.float32)))


def labeled_units(ctx: SampleContext) -> np.ndarray:
    """Every unit that holds a label, older labels included."""
    if not len(ctx.labels):
        return np.zeros(0, dtype=np.int64)
    return np.unique(ctx.labels["unit"].to_numpy(dtype=np.int64))


def open_units(ctx: SampleContext) -> np.ndarray:
    """The mapped units a new task can go to: unlabeled, and with the run at hand also among
    the run's candidates (units with imagery) and not queued; before any map, every
    candidate."""
    units = mapped_units(ctx)
    drop = labeled_units(ctx)
    p = ctx.project
    if p is not None:
        pool = np.asarray(p.candidates(), dtype=np.int64)
        units = np.intersect1d(units, pool) if len(units) else pool  # no map yet: anywhere
        drop = np.union1d(drop, sorted(p.memory().live_units()))
    return units[~np.isin(units, drop)]


class Sites(Sampler):
    """Given places, WGS84 (lon, lat) points, labeled at the units they fall in, in order and
    `batch_size` a round. A unit that has a label is not picked, also one from continue_from;
    points off the imagery, or on a tile not arrived yet, are left out until they have imagery.
    Put it first in `Pipeline.samplers` to label the places before the other samplers pick; as
    the only sampler of a run without a trainer, the run labels the places and stops."""

    def __init__(self, points):
        self.points = [(float(lon), float(lat)) for lon, lat in points]

    def units(self, dataset) -> list[int]:
        """The units with imagery that the points fall in, each once."""
        units = [dataset.unit_of(lon, lat) for lon, lat in self.points]
        units = [u for u in dict.fromkeys(units) if u is not None]
        return [u for u, ok in zip(units, dataset.valid_at(units)) if ok]

    def first(self, ctx: SampleContext, n: int) -> list[Pick]:
        if ctx.project is None:  # inside `check`, which maps the points itself
            return []
        done = set(labeled_units(ctx).tolist())  # units asked again: a tile may have arrived
        return [Pick(u) for u in self.units(ctx.project.pipeline.dataset) if u not in done]

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        return self.first(ctx, n)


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


def picks_of(sampler: Sampler, ctx: SampleContext, n: int) -> list[Pick]:
    """The sampler's picks: `first` before any map, `pick` after."""
    return sampler.first(ctx, n) if ctx.predicted_probs is None else sampler.pick(ctx, n)


def fill(
    samplers,
    ctx: SampleContext,
    pool: np.ndarray | None,
    n: int,
    queued=(),
    returned: dict[str, int] | None = None,
) -> list[tuple[str, Pick]]:
    """The batch as (sampler name, pick): each sampler in turn is asked for the slots the ones
    before left, and DIRA keeps the first of its picks it can use. A unit pick needs a unit of
    `pool` that is not queued and not picked already. Without a pool, check each unit's imagery
    directly and skip labeled units. A region pick needs a quadtree path.
    `returned`, if given, gets how many picks each sampler that was asked returned."""
    taken = {int(u) for u in queued}
    free = Pool(pool) if pool is not None else None
    if free is None:
        taken.update(labeled_units(ctx).tolist())
    out: list[tuple[str, Pick]] = []
    for s in samplers:
        if len(out) >= n:
            break
        name = name_of(s)
        picks = list(picks_of(s, ctx, n - len(out)))
        if returned is not None:
            returned[name] = len(picks)
        for p in picks:
            if len(out) >= n:
                break
            if not isinstance(p, Pick):
                raise TypeError(f"{name}.pick returned {type(p).__name__}; return Pick items")
            if p.location is None:
                parse(p.path)
            else:
                u = int(p.location)
                if u in taken:
                    continue
                if free is not None:
                    if u not in free:
                        continue
                else:
                    if ctx.project is None:
                        raise ValueError("checking picks without a pool requires a project")
                    ds = ctx.project.pipeline.dataset
                    if not 0 <= u < ds.n_units or not ds.valid_at([u])[0]:
                        continue
                taken.add(u)
            out.append((name, p))
    return out
