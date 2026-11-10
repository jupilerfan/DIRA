# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records for the spatial memory: one label task per sampler pick, created by that
sampler. A place pick sits at the leaf view that holds the place (never the map's guess, so the
labeler decides from the imagery alone); a region pick sits at its view (a path past the last
zoom is cut to its leaf), where the labeler pins a place. A pick's hint goes on the task line."""

from __future__ import annotations

from dira import quadtree
from dira.core import place
from dira.memory import TASK, Memory
from dira.run import Run
from dira.samplers import Pick


def leaf(ds, unit_m: float, lon: float, lat: float) -> str:
    return quadtree.path_at(ds, lon, lat, quadtree.depth(ds, unit_m))


def post(run: Run, mem: Memory, picks: list[tuple[str, Pick]], iteration: int) -> list[str]:
    """One task record per `(sampler name, pick)` for `iteration`; a place that comes back
    reopens its record."""
    ds, unit_m = run.pipeline.dataset, run.pipeline.unit_m
    depth = quadtree.depth(ds, unit_m)
    have = mem.by_place()
    ids = []
    for name, p in picks:
        hint = {"hint": p.hint.strip()} if p.hint.strip() else {}
        if not p.located:  # a path past the last zoom names the leaf that holds it
            path = quadtree.join(quadtree.parse(p.view_path)[:depth])
            ids.append(mem.add(TASK, path, name, iteration, meta=hint))
            continue
        key = place(p.lon, p.lat)
        if key in have:
            mem.reopen(have[key].id, iteration, hint)
            ids.append(have[key].id)
        else:
            ids.append(mem.add(TASK, leaf(ds, unit_m, *key), name, iteration, at=key, meta=hint))
    return ids
