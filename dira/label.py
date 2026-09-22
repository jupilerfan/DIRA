# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Parallel labeling: one headless sub-agent per open task due this iteration; each claims one in
the spatial memory. A labeler holding a `mistake` task reviews it (drop, or defend and label the
lookalike `review_mistake` moves it to); the harness applies the drops after the iteration. With
`[ablation] tools` off the harness claims the task itself and the labeler gets one image of the
site and no tools (`patch_job`)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dira import memory, meta, read
from dira.agents import prompts, runner
from dira.agents.swarm import fan_out
from dira.memory import Memory, Record
from dira.project import Project, timed
from dira.samplers import seed as seed_sampler


def _seed(project: Project) -> dict:
    """Open the first cells and post `batch_size` uniform seed sites for this iteration."""
    cells, units = seed_sampler.pick(project)
    tasks = meta.post_tasks(project, project.memory(), units, "seed")
    return {"iteration": project.iteration, "cells": cells, "sites": units, "tasks": tasks}


seed = timed(_seed, "seed")


def patch_job(project: Project, mem: Memory, rec: Record, job: str, run_dir: Path) -> runner.Job:
    """A labeler without tools: the harness claims `rec` for `job`, renders the one image of its
    site into the run dir, and the prompt carries the brief, the location and the caption."""
    pipeline = project.pipeline
    if rec.unit is None:
        raise ValueError(
            f"task {rec.id} ({rec.kind}) has no site; a labeler without tools cannot search"
        )
    mem.pick([rec.id], job)
    ds = pipeline.dataset
    buffer_m = float(project.ablation["patch_units"]) * float(ds.unit_m)
    caption, png = read.patch(ds, int(rec.unit), buffer_m)
    run_dir.mkdir(parents=True, exist_ok=True)
    image = run_dir / "patch.png"
    image.write_bytes(png)
    brief = mem.brief()
    text = brief.text if brief else "No brief: work from the imagery."
    site = pipeline.site(int(rec.unit)) | {"unit": int(rec.unit)}
    prompt = prompts.labeler_patch(pipeline, text, caption, site)
    return project.unit_job(prompt, run_dir, prompts.LABEL_SCHEMA, "patch", image=image)


def run_wave(project: Project, mem: Memory, run_root) -> dict[str, runner.Result]:
    """Finished jobs of an interrupted run are reused until the ledger accounts for them (a
    task marked done before its label and cost were written is ingested again), stale claims
    released; then one fresh job per open task due by this iteration, each briefed in its
    prompt."""
    results: dict[str, runner.Result] = {}
    t, accounted = project.iteration, project.accounted_jobs()
    for rec in mem.tasks("claimed", "done", st=mem.state()):
        job = str(rec.by)
        if rec.status == "done" and (job in accounted or not job.startswith(f"j{t}_")):
            continue  # ingested, or an earlier iteration's job: only j<t>_* live under run_root
        res = runner.cached_result(run_root / job)
        if res is not None:
            results[job] = res
        elif rec.status == "claimed":
            mem.release(rec.id)
    pipeline, st = project.pipeline, mem.state()
    due = [x for x in mem.tasks("open", st=st) if x.iteration <= t]
    start = len(list(run_root.glob("j*"))) if run_root.exists() else 0  # job ids: j<t>_<n>
    a, k = project.ablation, project.k
    rules = {
        "mistakes": bool(a["mistakes"]),
        "judge": int(k["iters_per_epoch"]) > 0,
        "notes": bool(a["notes"]),
        "history": bool(a["history"]),
    }
    jobs = []
    for i, rec in enumerate(due, start):
        job = f"j{t}_{i:02d}"
        if not a["tools"]:
            jobs.append(patch_job(project, mem, rec, job, run_root / job))
            continue
        prompt = prompts.labeler(pipeline, "\n".join(memory.briefing(mem, job, st)), **rules)
        jobs.append(project.unit_job(prompt, run_root / job, prompts.LABEL_SCHEMA, "labeler"))
    if jobs:
        results |= fan_out(
            jobs,
            workers=int(project.k["workers"]),
            budget_usd=project.remaining_usd(),
            run=project.run,
        )
    return results


def label(project: Project) -> dict:
    pipeline, t = project.pipeline, project.iteration
    it = project.it_dir()
    mem = project.memory()
    seeded = seed(project) if not mem.tasks() else None
    results = run_wave(project, mem, it / "runs" / "label")
    claims = mem.claims()
    names = {c.lower(): i for i, c in enumerate(pipeline.classes)}
    rows, usd = [], 0.0
    n = dict.fromkeys(("failed", "unclaimed", "unlocated", "unreviewed"), 0)
    for job, res in results.items():
        usd += res.cost_usd or 0.0
        rec = claims.get(job)
        if not res.ok:
            n["failed"] += 1  # the task stays open and is offered again
            if rec is not None and rec.status == "claimed":
                mem.release(rec.id)
            continue
        if rec is None:
            n["unclaimed"] += 1  # answered without a claim: no unit to attach the label to
            continue
        if rec.status == "open":
            continue  # reopened for a later iteration since this job finished: nothing to attach
        mine = [e for e in rec.events if e.get("by") == job]
        verdict = next((e["decision"] for e in mine if e["op"] == "review"), None)
        if rec.kind == "mistake":
            if verdict is None:  # answered without reviewing: the label stands, the answer goes
                n["unreviewed"] += 1
                if rec.status != "done":
                    mem.done(rec.id, job, "no review; answer ignored")
                continue
            if verdict == "defend":  # defended, no lookalike was free: nothing more to label
                continue
        if rec.unit is None:  # a goal task whose explorer never pinned a site
            n["unlocated"] += 1
            if rec.status != "done":
                mem.done(rec.id, job, "no site proposed for this goal")
            continue
        data = res.data or {}
        code = names.get(str(data.get("label", "")).strip().lower(), -1)
        rows.append(
            {
                "unit": int(rec.unit),
                "label": code,
                "confidence": data.get("confidence"),
                "reason": data.get("reason", res.note),
                "iteration": t,
                "dropped": False,
                "job": job,
            }
        )
        if rec.status != "done":
            reason = data.get("reason", "")
            mem.done(
                rec.id, job, f"label: {data.get('label')} ({data.get('confidence')}). {reason}"
            )
    old = project.labels()
    st = mem.state()
    reviews = [  # this iteration's verdicts, from the log: a task reopened later keeps them
        (x, e)
        for x in mem.tasks(st=st)
        for e in x.events
        if e["op"] == "review" and e["by"] in results
    ]
    drops = [int(x.unit) for x, e in reviews if e["decision"] == "drop" and x.unit is not None]
    old.loc[old["unit"].isin(drops) & (old["iteration"] < t), "dropped"] = True
    new = pd.DataFrame(rows, columns=old.columns)
    keep = ~(old["iteration"].eq(t) & old["unit"].isin(new["unit"]))
    project.write_labels(pd.concat([old[keep], new], ignore_index=True))
    if results:  # a resumed iteration with nothing left to do leaves no ledger line
        project.ledger(
            {"stage": "label", "n": len(results), "usd": round(usd, 4), "jobs": sorted(results)}
        )
    notes = sum(1 for r in mem.notes(st) if r.creator in results)
    found = sum(1 for j in results if (x := claims.get(j)) and x.meta.get("found_by") == j)
    summary = {
        "iteration": t,
        "n": len(results),
        "labeled": int((new["label"] >= 0).sum()),
        "abstained": int((new["label"] < 0).sum()),
        **n,
        "found": found,  # jobs that searched the region and proposed their own site
        "reviewed": len(reviews),
        "defended": sum(e["decision"] == "defend" for _, e in reviews),
        "dropped": len(drops),
        "lookalikes": sum(
            1 for x in mem.tasks(st=st) if x.kind == "similar" and x.creator in results
        ),
        "by_class": {
            pipeline.classes[c]: int(n) for c, n in new["label"].value_counts().items() if c >= 0
        },
        "usd": round(usd, 4),
        "total_labels": int(len(project.active_labels())),
        "notes": notes,
    }
    if seeded is not None:
        summary["seed"] = seeded
    (it / "label_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
