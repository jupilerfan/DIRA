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
from dira.run import Run, timed
from dira.stop import ran_out, stop_check

label = timed(_label.label, "label")
train = timed(_train.train, "train")
sample = timed(_sample.sample, "sample")
first = timed(_sample.first, "first")


def create(root: Path, cfg: Config) -> dict:
    p = Run.create(root, cfg)
    brief = cfg.project_dir / "BRIEF.md"  # a brief written before create is the agents' first read
    if brief.exists():
        text = brief.read_text()
    else:
        desc = str(cfg.project.get("description", "")).strip()
        text = f"{desc}\n\nClasses: {'; '.join(p.meta['classes'])}.".strip()
    Memory(p.root).add("brief", "", "system", 0, text)
    prior = cfg.project.get("continue_from")  # a finished run's labels and notes
    if prior:
        try:
            _label.import_run(p, Path(str(prior)).expanduser())
        except Exception:
            shutil.rmtree(p.root)  # no half-made run for a resume to pick up without the labels
            raise
    return status(p)


def status(run: Run) -> dict:
    return run.status()


def iterate(run: Run) -> dict:
    """One full pass: label the open tasks, train when the run maps, check whether to stop, and
    unless so sample the next batch; then the outputs of this iteration. A run without any task
    yet starts with the samplers' first batch, and so does a run without a map after
    continue_from's labels. Samplers that return no pick, with no task open, end the run."""
    t = run.iteration
    out = {"iteration": t}
    due = not run.pipeline.makes_map and not (run.it_dir(0) / "first.json").exists()
    if not run.memory().tasks() or due:
        run.progress(iteration=t, stage="first", finished=False, started=time.time())
        out["first"] = first(run)
    steps = [("label", label)]
    if run.pipeline.makes_map:
        steps.append(("train", train))
    for name, fn in steps:
        stage(run, name)  # each stage's start and, while the map is made, how far it got
        out[name] = fn(run)
    out["stop"] = stop_check(run)
    if not out["stop"]["stop"]:  # a run that stops asks no sampler: their picks would go unused
        stage(run, "sample")
        out["sample"] = sample(run)
        out["stop"] = ran_out(run, out["stop"], out["sample"], t)
    run.progress(iteration=t, stage="export", started=time.time(), mapped=None)
    out["export"] = _export.export(run, t)
    run.tidy()
    return out


def stage(run: Run, name: str) -> None:
    t = run.iteration
    run.progress(iteration=t, stage=name, finished=False, started=time.time(), mapped=None)


def run(run: Run, iters: int) -> list[dict]:
    log = []
    reason = f"{iters} iterations done"
    run.progress(finished=False, stopped=False, error=None)  # a resume ends no earlier mark
    run.warm()
    for _ in range(iters):
        r = iterate(run)
        log.append(r)
        if r["stop"]["stop"]:
            reason = r["stop"]["reason"]
            break
    run.progress(finished=True, reason=reason, stage="done")
    return log
