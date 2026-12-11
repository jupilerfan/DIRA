# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dira.dataset import Dataset, has_data, place
from dira.layout import Box, inside

if TYPE_CHECKING:
    import pandas as pd

    from dira.run import Run

RANDOM_TRIES = 20
VIEW_UNITS = 20


@dataclass
class Pick:
    lon: float
    lat: float
    buffer: float | None = None
    hint: str = ""


@dataclass(kw_only=True)
class SampleContext:
    dataset: Dataset
    region: Box
    unit_m: float
    places: Any
    predicted_probs: Any
    features: Any
    rng: np.random.Generator
    labels: pd.DataFrame
    run: Run | None = None

    def ask(self, prompt: str, schema: dict, image=None) -> dict | None:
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
    DIRA keeps the first `n` it can use and skips the rest: a place outside the region, without
    imagery, or picked twice in one round. A round whose samplers pick nothing ends the run.

    A `dira.Pick(lon, lat, buffer=None, hint="")` is one labeling job: a WGS84 place the
    labeler must label, and the view it starts from, `buffer` meters from the place to each edge
    (None: 20 times the labeled square). `Pick(*ctx.places[i])` picks the map pixel of row `i`.
    A place that has labels can be picked again; its labeler sees the earlier labels, and the
    Trainer decides what to make of several labels at one place. `hint`: optional, the line the
    labeler reads on what to look for, or what to outline.

    The `ctx` argument is a `dira.SampleContext` with `places` (`(n, 2)` lon and lat of the
    mapped pixels), `predicted_probs` (`(n, n_classes)`: argmax is the class, 1 minus the max the
    uncertainty) and `features` (`(n, d)`), row for row; `dataset` (the pipeline's first dataset);
    `unit_m` (the side of the labeled square); `rng` (seeded for each round); `labels` (every
    label so far, oldest first, one row each: `geometry` (WGS84 shapely), `label` (a class name),
    `code` (its index in Pipeline.classes), `lon`, `lat` (the shape's center), `iteration`, `job`,
    `note`, `attributes`, and `row`, the row of its center in `places` or -1); and `run`: the whole
    run, for anything else. `ctx.ask(prompt, schema, image)` runs one agent job on the run's CLI,
    for a sampler that needs a VLM; `ctx.capabilities` lists what that job may do (`"web"`). `run`
    is `None` inside `check`, where a sampler that needs it returns nothing.

    ```python
    from dira import Pick, Sampler
    from dira.samplers import open_rows


    class Spread(Sampler):
        def pick(self, ctx, n):
            rows = open_rows(ctx)
            return [Pick(*ctx.places[r]) for r in ctx.rng.permutation(rows)[: 2 * n]]
    ```

    `Pipeline.samplers` is a list. The loop asks each sampler in order for the slots that remain.
    Before the first map, and in every round of a run without a trainer, `places`,
    `predicted_probs` and `features` are None: handle that case in `pick`, for example with
    `dira.samplers.random_picks(ctx, n)` (random places with imagery in the region), or return
    nothing and leave the round to the samplers after it.
    """

    @abstractmethod
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]: ...


def random_picks(ctx: SampleContext, n: int) -> list[Pick]:
    return [Pick(lon, lat) for lon, lat in random_places(ctx, n)]


def random_places(ctx: SampleContext, n: int) -> list[tuple[float, float]]:
    from rasterio.warp import transform

    ds, region = ctx.dataset, ctx.region
    if n <= 0:
        return []
    west, south, east, north = region.bounds
    out: list[tuple[float, float]] = []
    for _ in range(RANDOM_TRIES * n):
        if len(out) >= n:
            break
        x, y = ctx.rng.uniform(west, east), ctx.rng.uniform(south, north)
        (lon,), (lat,) = transform(region.crs, "EPSG:4326", [x], [y])
        if has_data(ds, lon, lat, ctx.unit_m, region.crs):
            out.append((float(lon), float(lat)))
    return out


def open_rows(ctx: SampleContext) -> np.ndarray:
    P = ctx.predicted_probs
    if P is None:
        return np.zeros(0, dtype=np.int64)
    rows = np.flatnonzero(np.isfinite(np.asarray(P[:, 0], dtype=np.float32)))
    labeled = ctx.labels["row"].to_numpy(dtype=np.int64) if len(ctx.labels) else np.zeros(0)
    return rows[~np.isin(rows, labeled[labeled >= 0])]


def scores(ctx: SampleContext, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(ctx.predicted_probs[rows], dtype=np.float32).reshape(len(rows), -1)
    return 1.0 - P.max(1), P.argmax(1)


def fill(
    samplers, ctx: SampleContext, n: int, returned: dict[str, int] | None = None
) -> list[tuple[str, Pick]]:
    taken: set[tuple[float, float]] = set()
    out: list[tuple[str, Pick]] = []
    default = VIEW_UNITS * ctx.unit_m / 2
    for i, s in enumerate(samplers):
        if len(out) >= n:
            break
        name = type(s).__name__
        picks = list(s.pick(ctx, n - len(out)))
        if returned is not None:
            returned[f"{i}:{name}"] = len(picks)
        for p in picks:
            if len(out) >= n:
                break
            if not isinstance(p, Pick):
                raise TypeError(f"{name}.pick returned {type(p).__name__}; return Pick items")
            key = place(p.lon, p.lat) if ctx.run is None else ctx.run.site(p.lon, p.lat)
            if (
                key in taken
                or not inside(ctx.region, *key)
                or not has_data(ctx.dataset, *key, ctx.unit_m, ctx.region.crs)
            ):
                continue
            taken.add(key)
            buffer = float(p.buffer) if p.buffer else default
            out.append((name, Pick(key[0], key[1], buffer, p.hint)))
    return out
