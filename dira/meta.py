# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records for the spatial memory: what an agent needs to judge whether a site helps the
judge, posted at the unit's leaf view by the harness (`system`) or, for explore tasks, by the
judge."""

from __future__ import annotations

from dira import quadtree
from dira.memory import Memory
from dira.project import Project


def describe(project: Project, units) -> list[dict]:
    """One meta dict per unit: its cell and coordinates. A task line never carries the map's
    guess, so a fresh labeler decides from the imagery alone."""
    return [project.pipeline.site(int(u)) for u in units]


def leaf(ds, unit: int) -> str:
    return quadtree.path_of_unit(ds, int(unit), quadtree.depth(int(ds.side)))


def post_tasks(
    project: Project,
    mem: Memory,
    units,
    kind: str,
    extra: list[dict] | None = None,
) -> list[str]:
    """One task record per unit at its leaf view, for the iteration that labels it (seeds now,
    everything else next iteration); a unit that comes back reopens its record."""
    if len(units) == 0:
        return []
    t = project.iteration
    iteration = t if kind == "seed" else t + 1
    have = mem.by_unit()
    ds = project.pipeline.dataset
    ids = []
    for i, (u, m) in enumerate(zip(units, describe(project, units))):
        u = int(u)
        m |= (extra or [{}] * len(units))[i]
        if u in have:
            mem.reopen(have[u].id, kind, iteration, m)
            ids.append(have[u].id)
        else:
            ids.append(mem.add(kind, leaf(ds, u), "system", iteration, unit=u, meta=m))
    return ids


def post_explore(project: Project, mem: Memory, tasks: list[dict]) -> list[str]:
    """One open `explore` task per non-empty judge task, at the view it points to, for the next
    iteration. Its explorer pins the unit with `claim_task`; `view` keeps the judge's hint."""
    t = project.iteration
    ids = []
    for task in tasks:
        text = " ".join(str(task.get("task", "")).split())
        if not text:
            continue
        path = str(task.get("path") or "").strip()
        ids.append(mem.add("explore", path, "judge", t + 1, text, meta={"view": path or None}))
    return ids
