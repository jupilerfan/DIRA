# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Parallel labeling: one headless sub-agent per open task due this iteration; each claims one in
the spatial memory. A labeler holding a `review` task reviews it: `correct` (its answer replaces
the label after the iteration; an unknown or unchanged answer keeps it) or `defend` (the label
stays and the job labels the fill sampler's next site `review_mistake` moves it to)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dira import memory, meta
from dira.agents import prompts, runner
from dira.agents.swarm import fan_out
from dira.memory import Memory
from dira.project import LABEL_COLUMNS, LABELER_TOOLS, Project, timed
from dira.samplers import Pick, SampleContext, fill
from dira.samplers import seed as seed_sampler


def _seed(project: Project) -> dict:
    """Post this iteration's first batch: `batch_size` seed sites, one per tile, or the picks of
    the pipeline's first sampler that says it seeds (`seeds = True`, e.g. a fixed site list)."""
    seeder = next((s for s in project.pipeline.samplers if getattr(s, "seeds", False)), None)
    if seeder is not None:
        ctx = SampleContext(
            predicted_probs=None,
            features=None,
            rng=project.rng(salt=0),
            labels=project.labels(),
            project=project,
        )
        picks = fill([seeder], ctx, project.candidates(), int(project.k["batch_size"]))
        tiles, units = [], [int(p.location) for _, p in picks if p.location is not None]
    else:
        tiles, units = seed_sampler.pick(project)
        picks = [("seed", Pick(u)) for u in units]
    tasks = meta.post(project, project.memory(), picks, project.iteration)
    return {"iteration": project.iteration, "tiles": tiles, "sites": units, "tasks": tasks}


seed = timed(_seed, "seed")


def import_run(project: Project, donor: Path) -> dict:
    """Continue from another run of the same grid and classes: its active labels (the latest per
    unit) become this run's iteration-0 labels, each posted as a seed task done by the donor, so
    iteration 0 trains on them, and the donor's notes and latest judge findings carry over."""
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
    mem.add_answered(tasks, by, "label", 0)
    dm = d.memory()
    st = dm.state()
    carried = dm.notes(st) + dm.judge_latest(st)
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
    jobs = []
    for i, rec in enumerate(due, start):
        job = f"j{t}_{i:02d}"
        briefing = "\n".join(memory.briefing(mem, job, st))
        prompt = prompts.labeler(pipeline, briefing, judge=project.judged)
        jobs.append(project.unit_job(prompt, run_root / job, prompts.LABEL_SCHEMA, LABELER_TOOLS))
    if jobs:
        results |= fan_out(
            jobs,
            workers=int(project.k["workers"]),
            budget_usd=project.remaining_usd(),
            run=project.run,
        )
    return results


def corrections(
    new: pd.DataFrame, asked: set[int], held: pd.DataFrame
) -> tuple[pd.DataFrame, list[int]]:
    """This iteration's answers without the corrections that change nothing, and the units whose
    label a correction replaces. A correction replaces a label only with another class: an
    unknown or unchanged answer keeps the held label, so a review never deletes one."""
    old = held.drop_duplicates("unit", keep="last").set_index("unit")["label"]
    same = new["unit"].isin(asked) & (new["label"].lt(0) | new["label"].eq(new["unit"].map(old)))
    new = new[~same]
    return new, sorted(asked & set(new["unit"].astype(int)))


def label(project: Project) -> dict:
    pipeline, t = project.pipeline, project.iteration
    it = project.it_dir()
    mem = project.memory()
    seeded = seed(project) if not mem.tasks() else None
    results = run_labelers(project, mem, it / "runs" / "label")
    claims = mem.claims()
    codes = pipeline.codes()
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
        if rec.kind == "review":
            if verdict is None:  # answered without reviewing: the label stands, the answer goes
                n["unreviewed"] += 1
                if rec.status != "done":
                    mem.done(rec.id, job, "no review; answer ignored")
                continue
            if verdict == "defend":  # defended, no new site was free: nothing more to label
                continue
        if rec.unit is None:  # an explore task whose explorer never pinned a site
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
            f"iteration {t}: none of the {len(results)} labelers reached the unit server; "
            "check the CLI's login and resume"
        )
    st = mem.state()
    reviews = [  # this iteration's verdicts, from the log: a task reopened later keeps them
        (x, e)
        for x in mem.tasks(st=st)
        for e in x.events
        if e["op"] == "review" and e["by"] in results
    ]
    asked = {int(x.unit) for x, e in reviews if e["decision"] == "correct" and x.unit is not None}
    new, fixes = corrections(
        pd.DataFrame(rows, columns=LABEL_COLUMNS), asked, project.active_labels()
    )

    def merge(old: pd.DataFrame) -> pd.DataFrame:
        old.loc[old["unit"].isin(fixes) & (old["iteration"] < t), "dropped"] = True
        old = old[~old["job"].isin(new["job"])]  # a resumed iteration rewrites its own rows
        # a label a client set at a unit during this iteration outranks the labeler's answer
        held = old.loc[old["iteration"].eq(t) & ~old["dropped"], "unit"]
        return pd.concat([old, new[~new["unit"].isin(held)]], ignore_index=True)

    with project.labels_lock():  # a client may edit labels.parquet while a run labels
        project.write_labels(merge(project.labels()))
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
        "corrected": len(fixes),  # labels replaced; `correct` verdicts kept unchanged are not
        "refilled": sum(  # defended jobs moved to a new site
            1 for x in mem.tasks(st=st) if x.meta.get("mistake") and x.creator in results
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
