# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Parallel labeling: one headless sub-agent per open task due this iteration; each claims one in
the spatial memory. A labeler holding a `review` task reviews it: `correct` (its answer replaces
the label after the iteration; an unknown or unchanged answer keeps it) or `defend` (the label
stays and the job labels the fill sampler's next site `review_mistake` moves it to). With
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
from dira.project import LABEL_COLUMNS, Project, tile_ids, timed
from dira.samplers import Pick, SampleContext, fill
from dira.samplers import seed as seed_sampler

USER_JOB = "user"  # the `job` of labels a person set by hand (a web client's edits)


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
        n = int(project.k["batch_size"])
        picks = fill([seeder], ctx, project.candidates(), n)
        tasks = meta.post(project, project.memory(), picks, project.iteration)
        units = [int(p.location) for _, p in picks if p.location is not None]
        return {"iteration": project.iteration, "tiles": [], "sites": units, "tasks": tasks}
    tiles, units = seed_sampler.pick(project)
    seed_picks = [("seed", Pick(u)) for u in units]
    tasks = meta.post(project, project.memory(), seed_picks, project.iteration)
    return {"iteration": project.iteration, "tiles": tiles, "sites": units, "tasks": tasks}


seed = timed(_seed, "seed")


def import_seed(project: Project, donor: Path) -> dict:
    """Start from another run's first batch: the donor's iteration-0 labels become this run's,
    posted as seed tasks and marked done by the donor's jobs, so iteration 0 goes straight to
    training. The donor must be the same case, seed and batch: this run draws the same sites and
    checks the donor labeled them. Only labels move; the donor's notes and later drops stay."""
    donor = Path(donor)
    if not (donor / "labels.parquet").exists():
        raise ValueError(f"seed_from {donor}: not a run with labels")
    d = _donor(project, donor, "seed_from")
    for key in ("seed", "batch_size"):
        if project.k[key] != d.k[key]:
            raise ValueError(f"seed_from {donor}: {key} {d.k[key]} differs from {project.k[key]}")
    if project.holdout != set(tile_ids(project.pipeline.dataset, d.ablation["holdout_tiles"])):
        raise ValueError(f"seed_from {donor}: held-out tiles differ from this run's")
    labels = d.labels()
    rows = labels[labels["iteration"] == 0]
    if rows.empty:
        raise ValueError(f"seed_from {donor}: no iteration-0 labels")
    k = len(project.meta["classes"])
    if rows["unit"].duplicated().any() or not rows["label"].between(-1, k - 1).all():
        raise ValueError(f"seed_from {donor}: iteration-0 labels are not one valid label per unit")
    tiles, units = seed_sampler.pick(project)
    extra = set(rows["unit"].astype(int)) - set(units)
    if extra:
        raise ValueError(
            f"seed_from {donor}: labels at units this run does not draw: {sorted(extra)[:5]}"
        )
    mem = project.memory()
    picks = [("seed", Pick(u)) for u in units]
    ids = dict(zip(units, meta.post(project, mem, picks, project.iteration)))
    classes = project.meta["classes"]
    jobs = []
    for r in rows.itertuples(index=False):
        job = f"{donor.name}:{r.job}"
        tid = ids[int(r.unit)]
        mem.pick([tid], job)
        name = classes[int(r.label)] if int(r.label) >= 0 else "unknown"
        answer = r.answer if isinstance(r.answer, str) else name
        mem.done(tid, job, f"label: {answer} ({r.confidence}). {r.reason}")
        jobs.append(job)
    out = rows.assign(iteration=0, dropped=False, job=jobs)
    project.write_labels(out[LABEL_COLUMNS].reset_index(drop=True))
    return {
        "donor": str(donor),
        "tiles": tiles,
        "n": int(len(rows)),
        "abstained": int((rows["label"] < 0).sum()),
        "open": int(len(units) - len(rows)),
    }


def _donor(project: Project, donor: Path, key: str) -> Project:
    """Another run on this run's grid and classes, which `key` imports from."""
    if not (donor / "project.json").exists():
        raise ValueError(f"{key} {donor}: not a run")
    d = Project(donor)
    for k in ("n_units", "side", "classes"):
        if project.meta[k] != d.meta[k]:
            raise ValueError(f"{key} {donor}: {k} differs from this run's")
    return d


def import_run(project: Project, donor: Path) -> dict:
    """Continue from another run of the same grid and classes: its active labels (the latest per
    unit) become this run's iteration-0 labels, each posted as a seed task done by the donor, so
    iteration 0 trains on them, and the donor's notes and latest judge findings carry over."""
    donor = Path(donor)
    d = _donor(project, donor, "continue_from")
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
    abstain = bool(project.ablation["abstain"])
    prompt = prompts.labeler_patch(pipeline, text, caption, site, web=project.web, abstain=abstain)
    schema = prompts.label_schema(pipeline, abstain)
    return project.unit_job(prompt, run_dir, schema, "patch", image=image)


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
    a = project.ablation
    rules = {
        "mistakes": bool(a["mistakes"]),
        "judge": project.judged,
        "notes": bool(a["notes"]),
        "history": bool(a["history"]),
        "web": project.web,
        "abstain": bool(a["abstain"]),
    }
    schema = prompts.label_schema(pipeline, rules["abstain"])
    jobs = []
    for i, rec in enumerate(due, start):
        job = f"j{t}_{i:02d}"
        if not a["tools"]:
            jobs.append(patch_job(project, mem, rec, job, run_root / job))
            continue
        prompt = prompts.labeler(pipeline, "\n".join(memory.briefing(mem, job, st)), **rules)
        jobs.append(project.unit_job(prompt, run_root / job, schema, "labeler"))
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
        # a label the user set during this iteration outranks a labeler's answer at the same unit
        user = old["job"].eq(USER_JOB) & old["iteration"].eq(t) & ~old["dropped"]
        mine = new[~new["unit"].isin(old.loc[user, "unit"])]
        keep = ~(old["iteration"].eq(t) & old["unit"].isin(mine["unit"]) & old["job"].ne(USER_JOB))
        return pd.concat([old[keep], mine], ignore_index=True)

    project.edit_labels(merge)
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
