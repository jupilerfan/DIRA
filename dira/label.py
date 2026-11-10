# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Parallel labeling: one headless sub-agent per open task due this iteration; the harness
claims each job's task in the spatial memory and gives it in the prompt, and the job answers as
the pipeline's annotator asks, a class by default. The newest label at a place wins; the place's
earlier labels stay in labels.parquet as history (`dropped`)."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pandas as pd

from dira import memory, meta, spatial
from dira.agents import prompts, runner
from dira.agents.swarm import fan_out
from dira.annotator import Classify
from dira.core import place
from dira.memory import Memory
from dira.run import LABEL_COLUMNS, LABELER_TOOLS, Run, is_run


def import_run(run: Run, donor: Path) -> dict:
    """Continue from another run with the same classes: its active labels (the latest per
    place) become this run's iteration-0 labels, each posted as a task done by the donor, so
    iteration 0 trains on them. The donor's notes carry over only when both runs cover the same
    region: a note sits at a quadtree path, a quadrant of its own region."""
    donor = Path(donor)
    if not is_run(donor):
        raise ValueError(f"continue_from {donor}: not a run")
    d = Run(donor)
    if run.meta["classes"] != d.meta["classes"]:
        raise ValueError(f"continue_from {donor}: classes differ from this run's")
    same_region = all(run.meta.get(k) == d.meta.get(k) for k in ("crs", "bounds"))
    rows = d.active_labels().sort_values("iteration", kind="stable")
    rows = rows.drop_duplicates(["lon", "lat"], keep="last").reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"continue_from {donor}: no labels")
    pipeline, by = run.pipeline, donor.name
    mem = run.memory()
    classes = run.meta["classes"]
    tasks = []
    for r in rows.to_dict("records"):
        at = place(r["lon"], r["lat"])
        answer = r["answer"] if isinstance(r["answer"], str) else classes[int(r["label"])]
        text = Classify.note(r | {"answer": answer})
        tasks.append((meta.leaf(pipeline.dataset, pipeline.unit_m, *at), at, {}, text))
    mem.add_answered(tasks, by, 0)
    carried = d.memory().notes() if same_region else []
    for x in carried:  # "<donor>/<creator>": never read as one of this run's jobs
        mem.add(x.kind, x.path, f"{by}/{x.creator}", 0, x.text, x.at, x.meta)
    jobs = [f"{by}:{j}" for j in rows["job"]]
    run.write_labels(rows.assign(iteration=0, dropped=False, job=jobs)[LABEL_COLUMNS])
    run.settings["n_max"] += len(rows)  # the label budget is for new labels
    run.save()
    return {"donor": str(donor), "n": int(len(rows)), "memory": len(carried)}


def run_labelers(run: Run, mem: Memory, run_root) -> dict[str, runner.AgentJobResult]:
    """Finished jobs of an interrupted run are reused until the ledger accounts for them (a
    task marked done before its label and cost were written is ingested again), stale claims
    released; then one fresh job per open task due by this iteration, the task claimed for it and
    given in its prompt. `unit_server.job_tools` decides each job's tools."""
    results: dict[str, runner.AgentJobResult] = {}
    t, accounted = run.iteration, run.accounted_jobs()
    for rec in mem.tasks("claimed", "done", st=mem.state()):
        job = str(rec.by)
        if rec.status == "done" and (job in accounted or not job.startswith(f"j{t}_")):
            continue  # ingested, or an earlier iteration's job: only j<t>_* live under run_root
        res = runner.cached_result(run_root / job)
        if res is not None:
            results[job] = res
        elif rec.status == "claimed":
            mem.release(rec.id)
    pipeline, st = run.pipeline, mem.state()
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
    earlier = functools.partial(spatial.earlier_labels, run)
    caps = run.capabilities("labeler")
    web = "web" in caps
    for i, rec in enumerate(due, start):
        job = f"j{t}_{i:02d}"
        rec = mem.claim(rec.id, job)
        region = rec.at is None
        briefing = "\n".join(memory.briefing(mem, job, pipeline.dataset, earlier))
        prompt = prompts.labeler(pipeline, briefing, region, caps)
        jobs.append(
            run.unit_job(prompt, run_root / job, pipeline.annotator.schema, LABELER_TOOLS, web=web)
        )
    if jobs:
        results |= fan_out(jobs, workers=int(run.settings["workers"]), run=run.run_job)
    return results


def label(run: Run) -> dict:
    pipeline, t = run.pipeline, run.iteration
    it = run.it_dir()
    mem = run.memory()
    results = run_labelers(run, mem, it / "runs" / "label")
    claims = mem.claims()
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
        if rec.at is None:  # a region task whose labeler never pinned a site
            n["unlocated"] += 1
            if rec.status != "done":
                mem.done(rec.id, job, "no site proposed for this task")
            continue
        run_dir = it / "runs" / "label" / job
        new, note = pipeline.annotator.ingest(pipeline, res, *rec.at, t, run_dir)
        if not new:
            raise ValueError(
                f"{type(pipeline.annotator).__name__}.ingest gave no label rows for job {job}; "
                "return at least one, also for an answer such as 'nothing here'"
            )
        rows += new
        if rec.status != "done":
            mem.done(rec.id, job, note)
    blind = [j for j, r in results.items() if not r.ok and "no call reached" in str(r.note)]
    if results and len(blind) == len(results) and len(results) >= int(run.settings["batch_size"]):
        raise RuntimeError(  # the CLI lost its MCP tools (an expired token): stop, do not retry
            f"iteration {t}: none of the {len(results)} labelers reached the tool server; "
            "check the CLI's login and resume"
        )
    new = pd.DataFrame(rows, columns=LABEL_COLUMNS)

    def merge(old: pd.DataFrame) -> pd.DataFrame:
        old = old[~old["job"].isin(new["job"])].copy()  # a resumed iteration rewrites its rows
        # a label a client set at a place during this iteration outranks the labeler's answer
        held = keys(old[old["iteration"].eq(t) & ~old["dropped"]])
        add = new[pd.Series([k not in held for k in keys_of(new)], index=new.index, dtype=bool)]
        # the newest class at a place wins; an unknown answer leaves the place's label as it was
        answered = keys(add[add["label"] >= 0])
        hit = [k in answered for k in keys_of(old)]
        old.loc[pd.Series(hit, index=old.index, dtype=bool) & (old["iteration"] < t), "dropped"] = (
            True
        )
        return pd.concat([old, add], ignore_index=True)

    with run.labels_lock():  # a client may edit labels.parquet while a run labels
        old = run.labels()
        before = keys(old)
        run.write_labels(merge(old))
    if results:  # a resumed iteration with nothing left to do leaves no ledger line
        run.ledger_jobs("label", results)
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
        "relabeled": sum(k in before for k in keys_of(new)),  # places that held a label before
        "by_class": {
            pipeline.classes[c]: int(n) for c, n in new["label"].value_counts().items() if c >= 0
        },
        "usd": round(sum(r.cost_usd or 0.0 for r in results.values()), 4),
        "total_labels": int(len(run.active_labels())),
        "notes": notes,
    }
    (it / "label_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def keys_of(df: pd.DataFrame) -> list[tuple[float, float]]:
    return [place(a, b) for a, b in zip(df["lon"], df["lat"])]


def keys(df: pd.DataFrame) -> set[tuple[float, float]]:
    return set(keys_of(df))
