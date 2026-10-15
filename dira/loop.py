# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The loop as plain functions, shared by the MCP server and the CLI: label, train, sample,
export; `run` drives them and writes progress.json for `status`."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from dira import export as _export
from dira import label as _label
from dira import sample as _sample
from dira import train as _train
from dira.config import Config
from dira.memory import Memory
from dira.project import Project, timed

label = timed(_label.label, "label")
train = timed(_train.train, "train")
sample = timed(_sample.sample, "sample")
seed = _label.seed  # label runs it itself on a project without tasks; here for tests and tools
STAGES = (("label", label), ("train", train), ("sample", sample))
# One Copilot process serves many sessions, and each new process makes startup calls of its own.
# Replacing the process every few iterations bounds its memory and keeps startups few.
RECYCLE_EVERY = 3


def create(root: Path, cfg: Config) -> dict:
    p = Project.create(root, cfg)
    brief = cfg.project_dir / "BRIEF.md"  # a brief written before create is the agents' first read
    if brief.exists():
        text = brief.read_text()
    else:
        desc = str(cfg.project.get("description", "")).strip()
        text = f"{desc}\n\nClasses: {'; '.join(p.meta['classes'])}.".strip()
    Memory(p.root).add("brief", "", "system", 0, text)
    donor = cfg.project.get("seed_from")  # another run's first batch instead of labeling one
    if donor:
        _label.import_seed(p, Path(str(donor)).expanduser())
    prior = cfg.project.get("continue_from")  # a finished run's labels, notes and findings
    if prior:
        try:
            _label.import_run(p, Path(str(prior)).expanduser())
        except Exception:
            shutil.rmtree(p.root)  # no half-made run for a resume to pick up without the labels
            raise
    return status(p)


def status(project: Project) -> dict:
    return project.status()


def iterate(project: Project) -> dict:
    """One full pass: label the open tasks (seeding first on an empty project), train, sample
    the next batch (the judge reviews the map when the iteration closes an epoch) with the stop
    check, then the outputs of this iteration."""
    t = project.iteration
    out = {"iteration": t}
    for name, fn in STAGES:  # each stage's start and, while the map is made, how far it got
        project.progress(iteration=t, stage=name, finished=False, started=time.time(), mapped=None)
        out[name] = fn(project)
    project.progress(iteration=t, stage="export", started=time.time(), mapped=None)
    out["export"] = _export.export(project, t)
    project.tidy()
    if (t + 1) % RECYCLE_EVERY == 0:  # a fresh Copilot process now and then: see RECYCLE_EVERY
        project.recycle()
    return out


def run(project: Project, iters: int) -> list[dict]:
    log = []
    reason = f"{iters} iterations done"
    project.progress(finished=False, stopped=False, error=None)  # a resume ends no earlier mark
    project.warm()
    for _ in range(iters):
        r = iterate(project)
        log.append(r)
        if r["sample"]["stop"]:
            reason = r["sample"]["reason"]
            break
    project.progress(finished=True, reason=reason, stage="done")
    return log
