# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records for the spatial memory: what an agent needs to judge whether a site helps the
judge, posted at the unit's leaf view by the harness (`system`) or, for explore tasks, by the
judge."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dira import quadtree
from dira.memory import Memory
from dira.project import Project
from dira.train import model_for


def describe(project: Project, units) -> list[dict]:
    """One meta dict per unit: its site and, unless `[ablation] hints` is off, the labels its
    cell holds and, once a map exists, the map's class with its uncertainty and runner-up."""
    pipeline, t = project.pipeline, project.iteration
    it = project.it_dir(t)
    units = np.asarray(units, dtype=int)
    rows = [pipeline.site(int(u)) for u in units]
    if not project.ablation["hints"]:
        return rows
    labeled = project.active_labels()["unit"].to_numpy(dtype=int)  # empty frames are object
    per_cell = np.bincount(pipeline.unit_cell[labeled], minlength=int(pipeline.unit_cell.max()) + 1)
    for r in rows:
        r["labels_in_cell"] = int(per_cell[r["cell"]])
    trained = (it / "labels.parquet").exists() and len(pd.read_parquet(it / "labels.parquet"))
    if len(units) and trained and (it / "map_class.npy").exists():
        map_class = np.load(it / "map_class.npy")
        X = np.asarray(project.features()[units], dtype=np.float32)
        P = model_for(project, t).predict_proba(X)
        order = np.argsort(-P, axis=1)
        for i, r in enumerate(rows):
            pred = int(map_class[units[i]])  # the despeckled map the agents and judge see
            ru = int(order[i, 0] if order[i, 0] != pred else order[i, 1])
            r["predicted"] = pipeline.classes[pred]
            r["uncertainty"] = round(float(1.0 - P[i, pred]), 3)
            r["runner_up"] = f"{pipeline.classes[ru]} {P[i, ru]:.2f}"
    return rows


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
