# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Parallel labeling: one headless sub-agent per open task due this iteration; the harness
claims each job's task in the spatial memory and gives it in the prompt, and the job answers with a
class. The newest label at a unit wins; the unit's earlier labels stay in labels.parquet as
history (`dropped`)."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pandas as pd

from dira import memory, meta, spatial
from dira.agents import prompts, runner
from dira.agents.swarm import fan_out
from dira.memory import Memory
from dira.project import LABEL_COLUMNS, LABELER_TOOLS, Project


def import_run(project: Project, donor: Path) -> dict:
    """Continue from another run of the same grid and classes: its active labels (the latest per
    unit) become this run's iteration-0 labels, each posted as a task done by the donor, so
    iteration 0 trains on them, and the donor's notes carry over."""
    donor = Path(donor)
    if not (donor / "project.json").exists():
        raise ValueError(f"continue_from {donor}: not a run")
    d = Project(donor)
    for k in ("n_units", "side", "classes"):
        if project.meta[k] != d.meta[k]:
            raise ValueError(f"continue_from {donor}: {k} differs from this run's")
    rows = d.active_labels().sort_values("iteration", kind="stable")
    rows = rows.drop_duplicates("unit", keep="last").reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"continue_from {donor}: no labels")
    pipeline, by = project.pipeline, donor.name
    mem = project.memory()
    classes = project.meta["classes"]
    tasks = []
    for r in rows.to_dict("records"):
        u = int(r["unit"])
        answer = r["answer"] if isinstance(r["answer"], str) else classes[int(r["label"])]
        text = f"label: {answer} ({r['confidence']}). {r['reason']}"
        tasks.append((meta.leaf(pipeline.dataset, u), u, pipeline.site(u), text))
    mem.add_answered(tasks, by, 0)
    carried = d.memory().notes()
    for x in carried:  # "<donor>/<creator>": never read as one of this run's jobs
        mem.add(x.kind, x.path, f"{by}/{x.creator}", 0, x.text, x.unit, x.meta)
    jobs = [f"{by}:{j}" for j in rows["job"]]
    project.write_labels(rows.assign(iteration=0, dropped=False, job=jobs)[LABEL_COLUMNS])
    project.meta["constants"]["n_max"] += len(rows)  # the label budget is for new labels
    project.save()
    return {
        "donor": str(donor),
        "n": int(len(rows)),
        "tiles": sorted({str(t) for t in pipeline.dataset.tile_of(rows["unit"].to_numpy(int))}),
        "memory": len(carried),
    }


def run_labelers(project: Project, mem: Memory, run_root) -> dict[str, runner.Result]:
    """Finished jobs of an interrupted run are reused until the ledger accounts for them (a
    task marked done before its label and cost were written is ingested again), stale claims
    released; then one fresh job per open task due by this iteration, the task claimed for it and
    given in its prompt. `unit_server.job_tools` decides each job's tools."""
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
    start = 1 + max(
        (
            int(p.name.split("_", 1)[1])
            for p in run_root.glob(f"j{t}_[0-9]*")
            if p.is_dir() and p.name.split("_", 1)[1].isdecimal()
        ),
        default=-1,
    )
    jobs = []
    earlier = functools.partial(spatial.earlier_labels, project)
    caps = project.capabilities("labeler")
    web = "web" in caps
    for i, rec in enumerate(due, start):
        job = f"j{t}_{i:02d}"
        rec = mem.claim(rec.id, job)
        region = rec.unit is None
        briefing = "\n".join(memory.briefing(mem, job, pipeline.dataset, earlier))
        prompt = prompts.labeler(pipeline, briefing, region, caps)
        jobs.append(
            project.unit_job(prompt, run_root / job, prompts.LABEL_SCHEMA, LABELER_TOOLS, web=web)
        )
    if jobs:
        results |= fan_out(jobs, workers=int(project.k["workers"]), run=project.run)
    return results


def label(project: Project) -> dict:
    pipeline, t = project.pipeline, project.iteration
    it = project.it_dir()
    mem = project.memory()
    results = run_labelers(project, mem, it / "runs" / "label")
    claims = mem.claims()
    codes = pipeline.codes()
    rows = []
    n = dict.fromkeys(("failed", "unlocated"), 0)
    for job, res in results.items():
        rec = claims.get(job)
        if rec is None:
            continue  # never: the harness claims a task for every job it starts
        if not res.ok:
            n["failed"] += 1  # the task goes back to open for the next iteration
            if rec.status == "claimed":
                mem.release(rec.id)
            continue
        if rec.status == "open":
            continue  # reopened for a later iteration since this job finished: nothing to attach
        if rec.unit is None:  # a region task whose labeler never pinned a site
            n["unlocated"] += 1
            if rec.status != "done":
                mem.done(rec.id, job, "no site proposed for this task")
            continue
        data = res.data or {}
        answer = str(data.get("label", "")).strip()
        rows.append(
            {
                "unit": int(rec.unit),
                "label": codes.get(answer.lower(), -1),
                "answer": answer,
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
    blind = [j for j, r in results.items() if not r.ok and "no call reached" in str(r.note)]
    if results and len(blind) == len(results) and len(results) >= int(project.k["batch_size"]):
        raise RuntimeError(  # the CLI lost its MCP tools (an expired token): stop, do not retry
            f"iteration {t}: none of the {len(results)} labelers reached the tool server; "
            "check the CLI's login and resume"
        )
    new = pd.DataFrame(rows, columns=LABEL_COLUMNS)

    def merge(old: pd.DataFrame) -> pd.DataFrame:
        old = old[~old["job"].isin(new["job"])].copy()  # a resumed iteration rewrites its rows
        # a label a client set at a unit during this iteration outranks the labeler's answer
        held = old.loc[old["iteration"].eq(t) & ~old["dropped"], "unit"]
        add = new[~new["unit"].isin(held)]
        # the newest class at a unit wins; an unknown answer leaves the unit's label as it was
        answered = add.loc[add["label"] >= 0, "unit"]
        old.loc[old["unit"].isin(answered) & (old["iteration"] < t), "dropped"] = True
        return pd.concat([old, add], ignore_index=True)

    with project.labels_lock():  # a client may edit labels.parquet while a run labels
        old = project.labels()
        before = set(old["unit"].astype(int))
        project.write_labels(merge(old))
    if results:  # a resumed iteration with nothing left to do leaves no ledger line
        project.ledger_jobs("label", results)
    st = mem.state()
    notes = sum(1 for r in mem.notes(st) if r.creator in results)
    found = sum(1 for j in results if (x := claims.get(j)) and x.meta.get("found_by") == j)
    summary = {
        "iteration": t,
        "n": len(results),
        "labeled": int((new["label"] >= 0).sum()),
        "abstained": int((new["label"] < 0).sum()),
        **n,
        "found": found,  # jobs that searched a region and pinned their own site
        "relabeled": int(new["unit"].isin(before).sum()),  # units that held a label before
        "by_class": {
            pipeline.classes[c]: int(n) for c, n in new["label"].value_counts().items() if c >= 0
        },
        "usd": round(sum(r.cost_usd or 0.0 for r in results.values()), 4),
        "total_labels": int(len(project.active_labels())),
        "notes": notes,
    }
    (it / "label_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
