# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. The loop asks the pipeline's `Sampler`s, in order, for the places that
fill the batch: `first` before any map, `pick` after each training step. A sampler returns
`Pick`s, best first: a WGS84 place to label (`lon`, `lat`) or a region to search (`view_path`), each
with an optional `hint`. DIRA keeps the first picks it can use until the batch is full: a place
inside the region with imagery, not queued and not picked already. Every task names the sampler
that posted it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dira.dataset import Dataset, has_data, place
from dira.quadtree import inside, parse

if TYPE_CHECKING:
    import pandas as pd

    from dira.run import Run

M_PER_DEG = 111_320.0
FIRST_TRIES = 20  # random places drawn per slot before `first` gives up


@dataclass
class Pick:
    """One label task for the next iteration: a WGS84 place (`lon`, `lat`), or with no place a
    region to search (`view_path`, quadrant digits such as "2/4"; "" is the whole region), where the
    labeler pins a place. `hint` is an optional line on what to look for."""

    lon: float | None = None
    lat: float | None = None
    view_path: str = ""
    hint: str = ""

    @property
    def located(self) -> bool:
        return self.lon is not None and self.lat is not None


@dataclass(kw_only=True)
class SampleContext:
    """What a sampler sees. Row i of `predicted_probs` and `features` is the map pixel at
    `places[i]`. Before the first map, and in a run that makes no map, the three are None."""

    dataset: Dataset  # the pipeline's own imagery: its region, its `read`
    unit_m: float  # the side of the labeled square, in meters (`Pipeline.unit_m`)
    places: Any  # (n, 2) WGS84 lon and lat of each mapped pixel
    predicted_probs: Any  # (n, n_classes) the model's probabilities
    features: Any  # (n, d) the encoder's features
    rng: np.random.Generator  # seeded per iteration: a deterministic sampler stays reproducible
    labels: pd.DataFrame  # every label so far; `row` is its row in `places`, -1 off them
    run: Run | None = None  # the whole run: config, memory, agents; None in check

    def ask(self, prompt: str, schema: dict, image=None) -> dict | None:
        """One agent job on the run's coding CLI: `prompt` (with an optional `image` path), an
        answer shaped by the JSON `schema`. The parsed answer, or None when the job failed or
        there is no run (inside `check`)."""
        p = self.run
        if p is None:
            return None
        return p.ask(prompt, schema, image)

    @property
    def capabilities(self) -> tuple[str, ...]:
        return () if self.run is None else self.run.capabilities("sampler")


class Sampler(ABC):
    """
    Provide `pick(ctx, n) -> list[Pick]`: places to label next, best first. Return `n` or more;
    DIRA keeps the first `n` it can use and skips the rest: a place outside the region or without
    imagery, already queued or already picked.

    A `dira.Pick` is one label task:

    - `lon`, `lat`: a WGS84 place to label. `Pick(*ctx.places[i])` labels the map pixel of row
      `i`. A place that has labels can be picked again (the same `lon` and `lat`, as `ctx.labels`
      holds them); its labeler sees the earlier labels, and the newest label wins.
    - `view_path`: with no place, a region to search, as quadrant digits from the whole region
      (1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right; `"2/4"`; `""` is the whole region).
      The labeler zooms in and pins one place with `pin`.
    - `hint`: optional, the line the labeler reads on what to look for.

    Every task names the sampler that posted it (its class name).

    The `ctx` argument is a `dira.SampleContext` with `places` (`(n, 2)` lon and lat of the
    mapped pixels), `predicted_probs` (`(n, n_classes)`: argmax is the class, 1 minus the max the
    uncertainty) and `features` (`(n, d)`), row for row; `dataset` (the pipeline's imagery);
    `unit_m` (the side of the labeled square); `rng` (seeded for each iteration); `labels` (every
    label so far, one row each: `lon`, `lat`, `label`, `confidence`, `reason`, `iteration`,
    `dropped` for a place's older labels, ..., and `row`, its row in `places` or -1); and `run`:
    the whole run, for anything else (config `run.settings`, the trainer
    `run.pipeline.trainer`, memory, files).
    `ctx.ask(prompt, schema, image)` runs one agent job on the run's CLI, for a sampler that
    needs a VLM; `ctx.capabilities` lists what that job may do (`"web"`, from `[sampler]
    capabilities`), for its prompt. `run` is `None` inside `check`, where a sampler that needs
    it returns nothing. Put a sampler's own settings, such as a minimum distance, in its
    constructor. `dira.samplers.open_rows(ctx)` lists the unlabeled rows a new task can go to.

    ```python
    from dira import Pick, Sampler
    from dira.samplers import open_rows


    class Spread(Sampler):
        def pick(self, ctx, n):
            rows = open_rows(ctx)
            return [Pick(*ctx.places[r]) for r in ctx.rng.permutation(rows)[: 2 * n]]
    ```

    `Pipeline.samplers` is a list. The loop asks each sampler in order for the batch slots that
    remain. When there is no map, before the first one and in every iteration of a run without
    a trainer, it calls `first(ctx, n)` instead of `pick`, with `places`, `predicted_probs` and
    `features` None: the default picks random places with imagery in the region. Override it for
    another first batch. `dira.samplers.Sites` picks a fixed list of places. A run stops when its
    samplers return no pick and no task is open.
    """

    @abstractmethod
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]: ...

    def first(self, ctx: SampleContext, n: int) -> list[Pick]:
        """Before any map: `n` random places with imagery in the region."""
        return [Pick(lon, lat) for lon, lat in random_places(ctx, n)]


def random_places(ctx: SampleContext, n: int) -> list[tuple[float, float]]:
    """Up to `n` random WGS84 places inside the region's bounds that hold imagery; each draw
    reads the labeled square, and at most FIRST_TRIES draws are made per place."""
    from rasterio.warp import transform

    ds = ctx.dataset
    if ds.bounds is None or ds.crs is None or n <= 0:
        return []
    west, south, east, north = (float(v) for v in ds.bounds)
    out: list[tuple[float, float]] = []
    for _ in range(FIRST_TRIES * n):
        if len(out) >= n:
            break
        x, y = ctx.rng.uniform(west, east), ctx.rng.uniform(south, north)
        (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [x], [y])
        if has_data(ds, lon, lat, ctx.unit_m):
            out.append((float(lon), float(lat)))
    return out


def mapped_rows(ctx: SampleContext) -> np.ndarray:
    """The rows with a prediction; none before any map."""
    P = ctx.predicted_probs
    if P is None:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.isfinite(np.asarray(P[:, 0], dtype=np.float32)))


def labeled_rows(ctx: SampleContext) -> np.ndarray:
    """Every row that holds a label, older labels included."""
    if not len(ctx.labels) or "row" not in ctx.labels:
        return np.zeros(0, dtype=np.int64)
    rows = ctx.labels["row"].to_numpy(dtype=np.int64)
    return np.unique(rows[rows >= 0])


def open_rows(ctx: SampleContext) -> np.ndarray:
    """The mapped rows a new task can go to: unlabeled, and with the run at hand not queued."""
    rows = mapped_rows(ctx)
    drop = labeled_rows(ctx)
    p = ctx.run
    if p is not None and len(rows):
        live = np.array(sorted(p.memory().live_places()), dtype=np.float64).reshape(-1, 2)
        if len(live):
            drop = np.union1d(drop, p.current_map().rows(live[:, 0], live[:, 1]))
    return rows[~np.isin(rows, drop)]


def label_keys(labels) -> set[tuple[float, float]]:
    if not len(labels):
        return set()
    return {place(a, b) for a, b in zip(labels["lon"], labels["lat"])}


class Sites(Sampler):
    """Given places, WGS84 (lon, lat) points, labeled in order, `batch_size` a round. A place
    that has a label is not picked, also one from continue_from; places outside the region or
    without imagery are left out. Put it first in `Pipeline.samplers` to label the places before
    the other samplers pick; as the only sampler of a run without a trainer, the run labels the
    places and stops."""

    def __init__(self, points):
        self.points = [(float(lon), float(lat)) for lon, lat in points]

    def places(self, dataset, unit_m: float) -> list[tuple[float, float]]:
        """The points inside the region with imagery in their `unit_m` square, each once."""
        keys = list(dict.fromkeys(place(lon, lat) for lon, lat in self.points))
        return [p for p in keys if inside(dataset, *p) and has_data(dataset, *p, unit_m)]

    def first(self, ctx: SampleContext, n: int) -> list[Pick]:
        done = label_keys(ctx.labels)
        return [Pick(*p) for p in self.places(ctx.dataset, ctx.unit_m) if p not in done]

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        return self.first(ctx, n)


def scores(ctx: SampleContext, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(uncertainty, predicted class) of `rows`: 1 - the top probability, and its class."""
    P = np.asarray(ctx.predicted_probs[rows], dtype=np.float32).reshape(len(rows), -1)
    return 1.0 - P.max(1), P.argmax(1)


def meters(places: np.ndarray) -> np.ndarray:
    """(n, 2) WGS84 places as local meters (equirectangular around their mean latitude), for
    distances of up to a few kilometers."""
    p = np.asarray(places, dtype=np.float64).reshape(-1, 2)
    k = np.cos(np.radians(np.nanmean(p[:, 1]) if len(p) else 0.0))
    return np.stack([p[:, 0] * M_PER_DEG * k, p[:, 1] * M_PER_DEG], 1)


def spacing(ctx: SampleContext, min_sep_m: float | None) -> tuple[Any, float]:
    """(row positions in meters, least distance) for spacing a batch: `min_sep_m`, else the
    run's `[advanced] min_sep_m`; no spacing without the run or before a map."""
    p = ctx.run
    if p is None or ctx.places is None:
        return None, 0.0
    sep = p.settings.get("min_sep_m") if min_sep_m is None else min_sep_m
    return meters(ctx.places), float(sep or 0.0)


def name_of(sampler) -> str:
    """How tasks name the sampler that posted them."""
    return type(sampler).__name__


def picks_of(sampler: Sampler, ctx: SampleContext, n: int) -> list[Pick]:
    """The sampler's picks: `first` before any map, `pick` after."""
    return sampler.first(ctx, n) if ctx.predicted_probs is None else sampler.pick(ctx, n)


def fill(
    samplers,
    ctx: SampleContext,
    n: int,
    queued=(),
    returned: dict[str, int] | None = None,
) -> list[tuple[str, Pick]]:
    """The batch as (sampler name, pick): each sampler in turn is asked for the slots the ones
    before left, and DIRA keeps the first of its picks it can use. A place pick needs a place
    inside the region with imagery (one small read) that is not queued (`queued` holds place
    keys) and not picked already. A region pick needs a quadtree path. `returned`, if given, gets
    how many picks each sampler that was asked returned."""
    ds = ctx.dataset
    taken: set[tuple[float, float]] = set(queued)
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
            if not p.located:
                parse(p.view_path)
                out.append((name, p))
                continue
            key = place(p.lon, p.lat)
            if key in taken or not inside(ds, *key) or not has_data(ds, *key, ctx.unit_m):
                continue
            taken.add(key)
            out.append((name, Pick(key[0], key[1], p.view_path, p.hint)))
    return out
