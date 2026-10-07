# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The step after training: the pipeline's samplers pick the next batch, in order, each filling
the slots the ones before left; then the stop check; when the loop continues, the picks become
the next iteration's tasks, each naming its sampler, and `next.json` records them.

By default the judge sampler reviews the map on the iteration that closes an epoch and posts
areas to explore, the mistake sampler turns out-of-fold disagreements into reviews, and the
uncertainty sampler fills the rest with the least certain unlabeled units of every predicted
class."""

from __future__ import annotations

import json

import numpy as np

from dira import domain, meta
from dira.project import Project
from dira.samplers import Pick, SampleContext, fill, name_of, seed
from dira.stop import stop_check


def context(project: Project) -> SampleContext:
    """What every sampler of the current iteration sees: the model's probabilities, the
    features, the labels, and the run."""
    it = project.it_dir()
    return SampleContext(
        predicted_probs=domain.load_probs(it, len(project.pipeline.classes)),
        features=project.features(),
        rng=project.rng(salt=4),
        labels=project.labels(),
        project=project,
    )


SPARE = 64  # last-sampler units ranked past the batch for the jobs that defend a mistake


def spare(project: Project, picks: list[tuple[str, Pick]], extra: list[tuple[str, Pick]]) -> dict:
    """The last sampler's next units after the batch: a job that defends a mistake labels the
    first still free instead (`review_mistake`)."""
    if not any(p.meta.get("review") for _, p in picks):
        return {}
    return {
        "sampler": name_of(project.pipeline.samplers[-1]),
        "units": [int(p.location) for _, p in extra if p.location is not None],
    }


def sample(project: Project) -> dict:
    pipeline, k, t = project.pipeline, project.k, project.iteration
    it = project.it_dir()
    if not (it / "map_class.npy").exists():
        raise ValueError(f"iteration {t} has no map yet: run label and train before sample")
    ctx, batch = context(project), int(k["batch_size"])
    mem = project.memory()
    ranked = fill(pipeline.samplers, ctx, project.candidates(), batch, mem.live_units(), SPARE)
    picks, extra = ranked[:batch], ranked[batch:]
    out = stop_check(project)
    if out["stop"]:
        (it / "next.json").write_text(json.dumps(out, indent=1))
        return out
    new_blocks: list[int] = []
    if not project.tiled:  # a tiled run's domain holds every block of its tiles already
        new_blocks = seed.open_blocks(project, int(k["new_blocks_per_iter"]), project.rng(salt=2))
    ids = meta.post(project, mem, picks, t + 1)
    tasks: dict[str, list[str]] = {}
    for (name, _), i in zip(picks, ids):
        tasks.setdefault(name, []).append(i)
    sites = [int(p.location) for _, p in picks if p.location is not None]
    fresh = [
        int(p.location) for _, p in picks if p.location is not None and not p.meta.get("review")
    ]
    got = np.asarray(domain.load_map(it)[np.array(fresh, dtype=int)])
    out |= {
        "n_reviews": sum(1 for _, p in picks if p.meta.get("review")),
        "new_blocks": new_blocks,
        "new_sites": fresh,
        "n_explore": sum(1 for _, p in picks if p.location is None),
        "min_sep_m": float(k["min_sep_m"] or 0.0),
        "new_by_class": {
            pipeline.classes[c]: int(n)
            for c, n in zip(*np.unique(got[got >= 0], return_counts=True))
        },
        "next_sites": sorted(set(sites)),
        "tasks": tasks,
        "spare": spare(project, picks, extra),
    }
    (it / "next.json").write_text(json.dumps(out, indent=1))
    project.meta["iteration"] = t + 1
    project.save()
    return out
