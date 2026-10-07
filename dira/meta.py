# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records for the spatial memory: one per sampler pick, created by that sampler. A unit pick
is a `label` task, or a `review` when its meta asks for one, at the unit's leaf view with its block
and coordinates (never the map's guess, so a fresh labeler decides from the imagery alone); an
area pick is an `explore` task at its view with its hint as the task line."""

from __future__ import annotations

from dira import quadtree
from dira.memory import Memory
from dira.project import Project
from dira.samplers import Pick


def leaf(ds, unit: int) -> str:
    return quadtree.path_of_unit(ds, int(unit), quadtree.depth(int(ds.side)))


def post(project: Project, mem: Memory, picks: list[tuple[str, Pick]], iteration: int) -> list[str]:
    """One task record per `(sampler name, pick)` for `iteration`; a unit that comes back
    reopens its record."""
    pipeline = project.pipeline
    have = mem.by_unit()
    ids = []
    for name, p in picks:
        m = dict(p.meta)
        kind = "review" if m.pop("review", False) else "label"
        if p.location is None:
            ids.append(mem.add("explore", p.path, name, iteration, m.pop("hint", ""), meta=m))
            continue
        u = int(p.location)
        m = pipeline.site(u) | m
        if u in have:
            mem.reopen(have[u].id, kind, iteration, m)
            ids.append(have[u].id)
        else:
            ids.append(mem.add(kind, leaf(pipeline.dataset, u), name, iteration, unit=u, meta=m))
    return ids
