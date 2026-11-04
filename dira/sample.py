# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Where to label next. After training, the pipeline's samplers pick the next batch, in order,
each filling the slots the ones before left; the picks become the next iteration's label tasks,
each naming its sampler, and `next.json` records them. The loop asks them only when the stop
check lets the run go on. The run's first batch is the pipeline's sites, all of them (a trial's
first `batch_size`), or without sites the samplers' `first` picks. A run without a trainer has
no map, so it asks the samplers' `first` in every iteration."""

from __future__ import annotations

import json

import numpy as np

from dira import domain, meta
from dira.project import Project
from dira.samplers import Pick, SampleContext, fill, labeled_units

SITES_CREATOR = "sites"  # the creator of the site tasks, where picks carry their sampler's name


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


def post(project: Project, picks: list, iteration: int) -> tuple[list[int], dict]:
    """`picks` posted as `iteration`'s tasks: (unit sites, task ids by sampler)."""
    ids = meta.post(project, project.memory(), picks, iteration)
    tasks: dict[str, list[str]] = {}
    for (name, _), i in zip(picks, ids):
        tasks.setdefault(name, []).append(i)
    return [int(p.location) for _, p in picks if p.location is not None], tasks


def batch(project: Project, ctx: SampleContext) -> list:
    mem = project.memory()
    n = int(project.k["batch_size"])
    return fill(project.pipeline.samplers, ctx, project.candidates(), n, mem.live_units())


def first(project: Project) -> dict:
    """The run's first batch: every site of the pipeline with imagery, or without sites the
    samplers' `first` picks (random units with imagery by default). Sites that continue_from's
    labels cover are not labeled again, and a trial labels only its first `batch_size` sites."""
    t, pipeline = project.iteration, project.pipeline
    out: dict = {"iteration": t}
    if pipeline.sites:
        units = pipeline.site_units()
        out["skipped"] = len(pipeline.sites) - len(units)  # off the imagery, or a unit's second
        labeled = set(project.active_labels()["unit"].astype(int))
        out["already_labeled"] = sum(u in labeled for u in units)
        units = [u for u in units if u not in labeled]
        if project.snapshot.project.get("trial"):
            out["held_back"] = max(len(units) - int(project.k["batch_size"]), 0)
            units = units[: int(project.k["batch_size"])]
        picks = [(SITES_CREATOR, Pick(u)) for u in units]
    else:
        picks = batch(project, context(project, mapped=False))
    out["sites"], out["tasks"] = post(project, picks, t)
    (project.it_dir() / "first.json").write_text(json.dumps(out, indent=1))
    return out


def sample(project: Project) -> dict:
    pipeline, k, t = project.pipeline, project.k, project.iteration
    it = project.it_dir()
    has_map = (it / domain.MAP).exists()
    if pipeline.makes_map and not has_map:
        raise ValueError(f"iteration {t} has no map yet: run label and train before sample")
    ctx = context(project, mapped=has_map)
    picks = batch(project, ctx)
    sites, tasks = post(project, picks, t + 1)
    fresh = [u for u in sites if u not in set(labeled_units(ctx).tolist())]
    out: dict = {
        "new_sites": fresh,
        "n_relabel": len(sites) - len(fresh),
        "n_region": sum(1 for _, p in picks if p.location is None),
        "min_sep_m": float(k["min_sep_m"] or 0.0),
    }
    if has_map:
        got = np.asarray(domain.load_map(it)[np.array(fresh, dtype=int)])
        out["new_by_class"] = {
            pipeline.classes[c]: int(n)
            for c, n in zip(*np.unique(got[got >= 0], return_counts=True))
        }
    out |= {"next_sites": sorted(set(sites)), "tasks": tasks}
    (it / "next.json").write_text(json.dumps(out, indent=1))
    project.meta["iteration"] = t + 1
    project.save()
    return out
