# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. After training, the pipeline's samplers pick the next batch, in order,
each filling the slots the ones before left; the picks become the next iteration's label tasks,
each naming its sampler, and `next.json` records them. The loop asks them only when the stop
check lets the run go on. Before the first map, `first` asks the samplers' `first` for the run's
first batch. A run without a trainer has no map, so it asks the samplers' `first` in every
iteration."""

from __future__ import annotations

import json

import numpy as np

from dira import domain, meta
from dira.project import Project
from dira.samplers import SampleContext, fill, label_keys


def context(project: Project, mapped: bool = True) -> SampleContext:
    """What every sampler of the current iteration sees: the iteration's map (its places, the
    model's probabilities and the features), the labels with their map rows, and the run;
    before any map (`mapped` False) no map."""
    labels = project.labels()
    m = project.current_map() if mapped else None
    if m is not None and not len(m):  # every labeler abstained: pick as before any map
        m = None
    if m is not None:
        labels["row"] = m.rows(labels["lon"].to_numpy(), labels["lat"].to_numpy())
        feats = project.map_features(m)
    else:
        labels["row"] = -1
        feats = None
    return SampleContext(
        dataset=project.pipeline.dataset,
        places=None if m is None else m.places,
        predicted_probs=None if m is None else m.probs,
        features=feats,
        rng=project.rng(salt=4),
        labels=labels,
        project=project,
    )


def post(project: Project, picks: list, iteration: int) -> tuple[list, dict]:
    """`picks` posted as `iteration`'s tasks: (their places, task ids by sampler)."""
    ids = meta.post(project, project.memory(), picks, iteration)
    tasks: dict[str, list[str]] = {}
    for (name, _), i in zip(picks, ids):
        tasks.setdefault(name, []).append(i)
    return [[p.lon, p.lat] for _, p in picks if p.located], tasks


def batch(project: Project, ctx: SampleContext, returned: dict | None = None) -> list:
    n = int(project.settings["batch_size"])
    return fill(project.pipeline.samplers, ctx, n, project.memory().live_places(), returned)


def first(project: Project) -> dict:
    """The run's first batch, before any map: the samplers' `first` picks (random places with
    imagery by default) become this iteration's tasks."""
    t = project.iteration
    sites, tasks = post(project, batch(project, context(project, mapped=False)), t)
    out = {"iteration": t, "sites": sites, "tasks": tasks}
    (project.it_dir() / "first.json").write_text(json.dumps(out, indent=1))
    return out


def sample(project: Project) -> dict:
    pipeline, settings, t = project.pipeline, project.settings, project.iteration
    it = project.it_dir()
    has_map = (it / domain.MAP).exists()
    if pipeline.makes_map and not has_map:
        raise ValueError(f"iteration {t} has no map yet: run label and train before sample")
    ctx = context(project, mapped=has_map)
    returned: dict[str, int] = {}
    picks = batch(project, ctx, returned)
    sites, tasks = post(project, picks, t + 1)
    done = label_keys(ctx.labels)
    fresh = [s for s in sites if (s[0], s[1]) not in done]
    out: dict = {
        "new_sites": fresh,
        "n_relabel": len(sites) - len(fresh),
        "n_region": sum(1 for _, p in picks if not p.located),
        "min_sep_m": float(settings["min_sep_m"] or 0.0),
    }
    m = project.current_map() if has_map and fresh else None
    if m is not None and len(m):
        f = np.array(fresh, dtype=np.float64)
        rows = m.rows(f[:, 0], f[:, 1])
        got = np.where(rows >= 0, m.map_class[np.maximum(rows, 0)], -1)
        out["new_by_class"] = {
            pipeline.classes[c]: int(n)
            for c, n in zip(*np.unique(got[got >= 0], return_counts=True))
        }
    out |= {"next_sites": sites, "tasks": tasks, "returned": returned}
    (it / "next.json").write_text(json.dumps(out, indent=1))
    project.meta["iteration"] = t + 1
    project.save()
    return out
