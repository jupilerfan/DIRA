# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The step after training: the pipeline's samplers pick the next batch, in order, each filling
the slots the ones before left; then the stop check; when the loop continues, the picks become
the next iteration's tasks and `next.json` records them.

By default the judge sampler reviews the map on the iteration that closes an epoch and posts
sub-region `explore` tasks, the mistake sampler turns out-of-fold disagreements into `mistake`
reviews, and the uncertainty sampler fills the rest with the least certain unlabeled units of
every predicted class."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from dira import domain, meta
from dira.project import Project
from dira.samplers import Pick, SampleContext, fill, kind_of, seed
from dira.stop import stop_check


def context(project: Project) -> SampleContext:
    """What every sampler of the current iteration looks at: the map, the features, the run."""
    pipeline, k, it = project.pipeline, project.k, project.it_dir()
    map_class, unc = domain.load(it)
    return SampleContext(
        map_class=map_class,
        uncertainty=unc,
        features=project.features(),
        unit_xy=pipeline.unit_xy,
        min_sep_m=float(k["min_sep_m"]) if pipeline.unit_xy is not None else 0.0,
        rng=project.rng(salt=4),
        project=project,
        labels=project.labels(),
        queued=project.memory().live_units(),
    )


SPARE = 64  # fill-sampler units ranked past the batch for the jobs that defend a mistake


def spare(project: Project, ctx: SampleContext, picks: list[Pick]) -> dict:
    """The fill sampler's next units after the batch, ranked with the batch's context: a job
    that defends a mistake labels the first still free instead (`review_mistake`)."""
    fill_sampler = project.pipeline.samplers[-1]
    if kind_of(fill_sampler) == "explore" or not any(p.kind == "mistake" for p in picks):
        return {}
    taken = {int(p.unit) for p in picks if p.unit is not None}
    more = fill(
        [fill_sampler], replace(ctx, queued=ctx.queued | taken), project.candidates(), SPARE
    )
    return {
        "kind": kind_of(fill_sampler),
        "units": [int(p.unit) for p in more if p.unit is not None],
    }


def sample(project: Project) -> dict:
    pipeline, k, t = project.pipeline, project.k, project.iteration
    it = project.it_dir()
    if not (it / "map_class.npy").exists():
        raise ValueError(f"iteration {t} has no map yet: run label and train before sample")
    ctx, batch = context(project), int(k["batch_size"])
    picks = fill(pipeline.samplers, ctx, project.candidates(), batch)
    out = stop_check(project)
    if out["stop"]:
        (it / "next.json").write_text(json.dumps(out, indent=1))
        return out
    new_cells: list[int] = []
    if not project.tiled:  # a tiled run's domain holds every cell of its tiles already
        new_cells = seed.open_cells(project, int(k["new_cells_per_iter"]), project.rng(salt=2))
    ids = meta.post(project, project.memory(), picks, t + 1)
    tasks: dict[str, list[str]] = {}
    for p, i in zip(picks, ids):
        tasks.setdefault(p.kind, []).append(i)
    labeled = set(ctx.labels["unit"].astype(int)) if ctx.labels is not None else set()
    sites = [int(p.unit) for p in picks if p.unit is not None]
    fresh = [u for u in sites if u not in labeled]  # new sites: the fill, whatever its kind
    got = ctx.map_class[np.array(fresh, dtype=int)]
    out |= {
        "n_mistakes": len(tasks.get("mistake", [])),
        "new_cells": new_cells,
        "uncertain": fresh,
        "n_explore": len(tasks.get("explore", [])),
        "min_sep_m": ctx.min_sep_m,
        "uncertain_by_class": {
            pipeline.classes[c]: int(n) for c, n in zip(*np.unique(got, return_counts=True))
        },
        "next_sites": sorted(set(sites)),
        "tasks": tasks,
        "spare": spare(project, ctx, picks),
    }
    (it / "next.json").write_text(json.dumps(out, indent=1))
    project.meta["iteration"] = t + 1
    project.save()
    return out
