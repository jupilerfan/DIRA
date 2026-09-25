# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records for the spatial memory: one per sampler pick. A unit pick sits at the unit's leaf
view with its cell and coordinates (never the map's guess, so a fresh labeler decides from the
imagery alone); a sub-region pick sits at that view with its hint as the task line."""

from __future__ import annotations

from dira import quadtree
from dira.memory import Memory
from dira.project import Project
from dira.samplers import Pick


def leaf(ds, unit: int) -> str:
    return quadtree.path_of_unit(ds, int(unit), quadtree.depth(int(ds.side)))


def post(project: Project, mem: Memory, picks: list[Pick], iteration: int) -> list[str]:
    """One task record per pick for `iteration`; a unit that comes back reopens its record."""
    pipeline = project.pipeline
    have = mem.by_unit()
    ids = []
    for p in picks:
        if p.unit is None:
            ids.append(mem.add(p.kind, p.path, p.creator, iteration, p.hint, meta=dict(p.meta)))
            continue
        u = int(p.unit)
        m = pipeline.site(u) | p.meta
        if u in have:
            mem.reopen(have[u].id, p.kind, iteration, m)
            ids.append(have[u].id)
        else:
            ids.append(
                mem.add(p.kind, leaf(pipeline.dataset, u), p.creator, iteration, unit=u, meta=m)
            )
    return ids
