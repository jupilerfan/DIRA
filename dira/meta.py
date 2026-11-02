# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records for the spatial memory: one label task per sampler pick, created by that
sampler. A unit pick sits at the unit's leaf view with its tile and coordinates (never the map's
guess, so the labeler decides from the imagery alone); a region pick sits at its view (a path
past the last zoom is cut to its leaf), where the labeler pins a unit. A pick's hint goes on the
task line."""

from __future__ import annotations

from dira import quadtree
from dira.memory import TASK, Memory
from dira.project import Project
from dira.samplers import Pick


def leaf(ds, unit: int) -> str:
    return quadtree.path_of_unit(ds, int(unit), quadtree.depth(int(ds.side)))


def post(project: Project, mem: Memory, picks: list[tuple[str, Pick]], iteration: int) -> list[str]:
    """One task record per `(sampler name, pick)` for `iteration`; a unit that comes back
    reopens its record."""
    pipeline = project.pipeline
    depth = quadtree.depth(int(pipeline.dataset.side))
    have = mem.by_unit()
    ids = []
    for name, p in picks:
        hint = {"hint": p.hint.strip()} if p.hint.strip() else {}
        if p.location is None:  # a path past the last zoom names the leaf that holds it
            path = quadtree.join(quadtree.parse(p.path)[:depth])
            ids.append(mem.add(TASK, path, name, iteration, meta=hint))
            continue
        u = int(p.location)
        m = pipeline.site(u) | hint
        if u in have:
            mem.reopen(have[u].id, iteration, m)
            ids.append(have[u].id)
        else:
            ids.append(mem.add(TASK, leaf(pipeline.dataset, u), name, iteration, unit=u, meta=m))
    return ids
