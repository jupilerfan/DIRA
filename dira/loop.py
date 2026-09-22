# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The loop as plain functions, shared by the MCP server and the CLI: label, train, judge, next,
export; `run` drives them and writes progress.json for `status`."""

from __future__ import annotations

from pathlib import Path

from dira import export as _export
from dira import judge as _judge
from dira import label as _label
from dira import next as _next
from dira import train as _train
from dira.config import Config
from dira.memory import Memory
from dira.project import Project, timed

label = timed(_label.label, "label")
train = timed(_train.train, "train")
judge = timed(_judge.judge, "judge")
next = timed(_next.next, "next")  # noqa: A001
seed = _label.seed  # label runs it itself on a project without tasks; here for tests and tools
STAGES = (("label", label), ("train", train), ("judge", judge), ("next", next))
# The Copilot process keeps every session it served in memory (gigabytes per iteration), while
# every new process asks GitHub's API for its MCP policy (an hourly quota shared by the account).
# Replacing the process every few iterations bounds the memory without burning the quota.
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
    return status(p)


def status(project: Project) -> dict:
    return project.status()


def iterate(project: Project) -> dict:
    """One full pass: label the open tasks (seeding first on an empty project), train, judge
    when the iteration closes an epoch, the stop check and the next batch, then the outputs of
    this iteration."""
    t = project.iteration
    out = {"iteration": t}
    for name, fn in STAGES:
        project.progress(iteration=t, stage=name, finished=False)
        out[name] = fn(project)
    project.progress(iteration=t, stage="export")
    out["export"] = _export.export(project, t)
    if (t + 1) % RECYCLE_EVERY == 0:  # a fresh Copilot process now and then: see RECYCLE_EVERY
        project.recycle()
    return out


def run(project: Project, iters: int) -> list[dict]:
    log = []
    reason = f"{iters} iterations done"
    project.warm()
    for _ in range(iters):
        r = iterate(project)
        log.append(r)
        if r["next"]["stop"]:
            reason = r["next"]["reason"]
            break
    project.progress(finished=True, reason=reason, stage="done")
    return log
