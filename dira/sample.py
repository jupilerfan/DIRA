# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. After training, the pipeline's samplers pick the next batch, in order,
each filling the slots the ones before left; then the stop check; when the loop continues, the
picks become the next iteration's label tasks, each naming its sampler, and `next.json` records
them. Before the first map, `first` asks the samplers' `first` for the run's first batch."""

from __future__ import annotations

import json

import numpy as np

from dira import domain, meta
from dira.project import Project
from dira.samplers import SampleContext, fill, labeled_units
from dira.stop import stop_check


def context(project: Project, mapped: bool = True) -> SampleContext:
    """What every sampler of the current iteration sees: the model's probabilities, the
    features, the labels, and the run; before any map (`mapped` False) no probabilities and no
    features."""
    return SampleContext(
        predicted_probs=domain.load_probs(project.it_dir()) if mapped else None,
        features=project.features() if mapped else None,
        rng=project.rng(salt=4),
        labels=project.labels(),
        project=project,
    )


def post(project: Project, ctx: SampleContext, iteration: int) -> tuple[list, list[int], dict]:
    """The samplers' batch posted as `iteration`'s tasks: (picks, unit sites, task ids by
    sampler)."""
    mem = project.memory()
    batch = int(project.k["batch_size"])
    picks = fill(project.pipeline.samplers, ctx, project.candidates(), batch, mem.live_units())
    ids = meta.post(project, mem, picks, iteration)
    tasks: dict[str, list[str]] = {}
    for (name, _), i in zip(picks, ids):
        tasks.setdefault(name, []).append(i)
    return picks, [int(p.location) for _, p in picks if p.location is not None], tasks


def first(project: Project) -> dict:
    """The run's first batch, before any map: the samplers' `first` picks (random units with
    imagery by default) become this iteration's tasks."""
    t = project.iteration
    _, sites, tasks = post(project, context(project, mapped=False), t)
    out = {"iteration": t, "sites": sites, "tasks": tasks}
    (project.it_dir() / "first.json").write_text(json.dumps(out, indent=1))
    return out


def sample(project: Project) -> dict:
    pipeline, k, t = project.pipeline, project.k, project.iteration
    it = project.it_dir()
    if not (it / domain.MAP).exists():
        raise ValueError(f"iteration {t} has no map yet: run label and train before sample")
    out = stop_check(project)
    if out["stop"]:  # the samplers are not asked: their picks would go unused
        (it / "next.json").write_text(json.dumps(out, indent=1))
        return out
    ctx = context(project)
    picks, sites, tasks = post(project, ctx, t + 1)
    fresh = [u for u in sites if u not in set(labeled_units(ctx).tolist())]
    got = np.asarray(domain.load_map(it)[np.array(fresh, dtype=int)])
    out |= {
        "new_sites": fresh,
        "n_relabel": len(sites) - len(fresh),
        "n_region": sum(1 for _, p in picks if p.location is None),
        "min_sep_m": float(k["min_sep_m"] or 0.0),
        "new_by_class": {
            pipeline.classes[c]: int(n)
            for c, n in zip(*np.unique(got[got >= 0], return_counts=True))
        },
        "next_sites": sorted(set(sites)),
        "tasks": tasks,
    }
    (it / "next.json").write_text(json.dumps(out, indent=1))
    project.meta["iteration"] = t + 1
    project.save()
    return out
