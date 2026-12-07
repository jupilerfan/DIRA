# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from dira import labels as lab
from dira.agents import prompts, runner
from dira.agents.unit_server import PICK
from dira.core import read_json
from dira.run import Run
from dira.samplers import Pick
from dira.view import pick_square

PICKS = "picks.json"
TOOLS = ("read", "draw")
MAX_WORKERS = 48


def picks_of(run: Run, t: int | None = None) -> list[Pick]:
    return [Pick(**p) for p in read_json(run.it_dir(t) / PICKS, [])]


def brief(run: Run) -> str:
    path = run.root / "BRIEF.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def commit(run: Run, job_dir: Path, ok: bool, pick: Pick) -> str:
    if not ok:
        return "failed"
    rows = lab.load(job_dir / lab.FILE)
    square = pick_square(pick.lon, pick.lat, run.pipeline.unit_m, run.pipeline.region.crs)
    hit = [lab.covers_pick(g, square) for g, c in zip(rows["geometry"], rows["label"]) if c]
    if not any(hit):
        return "no pick label"
    with run.labels_lock():
        lab.append(run.root / lab.FILE, rows)
    return "committed"


def label(run: Run) -> dict:
    t, it = run.iteration, run.it_dir()
    pipeline, root = run.pipeline, it / "runs" / "label"
    done = lab.committed_jobs(run.root / lab.FILE)
    caps = run.capabilities("labeler")
    text = brief(run)
    jobs, picks, names, cached = [], {}, [], set()
    for i, pick in enumerate(picks_of(run)):
        name = f"j{t}_{i:02d}"
        names.append(name)
        job_dir = root / name
        if name in done:
            continue
        if runner.cached_result(job_dir) is None:
            (job_dir / lab.FILE).unlink(missing_ok=True)
        else:
            cached.add(name)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / PICK).write_text(json.dumps(asdict(pick)), encoding="utf-8")
        prompt = prompts.labeler(pipeline, pick, text, caps, run.settings["image_budget"])
        jobs.append(run.unit_job(prompt, job_dir, prompts.SCHEMA, TOOLS, web="web" in caps))
        picks[name] = pick
    results: dict[str, runner.AgentJobResult] = {}
    if jobs:
        with ThreadPoolExecutor(
            max_workers=min(int(run.settings["batch_size"]), MAX_WORKERS)
        ) as pool:
            results = dict(zip(picks, pool.map(run.run_job, jobs)))
    accounted = run.accounted_jobs()
    outcome = {j: "committed" for j in names if j in done}
    for j, r in results.items():
        outcome[j] = commit(run, root / j, r.ok, picks[j])
        if j not in cached or j not in accounted:
            run.ledger_jobs("label", {j: r})
    blind = [j for j, r in results.items() if not r.ok and "no call reached" in str(r.note)]
    if results and len(blind) == len(results) and len(results) >= int(run.settings["batch_size"]):
        raise RuntimeError(
            f"iteration {t}: none of the {len(results)} labelers reached the tool server; "
            "check the CLI's login and resume"
        )
    rows = lab.load(run.root / lab.FILE)
    new = rows[rows["job"].isin(list(outcome))]
    count = Counter(outcome.values())
    summary = {
        "iteration": t,
        "n": len(outcome),
        "committed": count["committed"],
        "failed": count["failed"],
        "no_pick_label": count["no pick label"],
        "labels": int(new["label"].notna().sum()),
        "notes": int(new["label"].isna().sum()),
        "by_class": {str(k): int(v) for k, v in new["label"].value_counts().items()},
        "usd": round(sum(runner.saved_result(root / j).cost_usd or 0.0 for j in outcome), 4),
        "total_labels": int(rows["label"].notna().sum()),
        "jobs": dict(sorted(outcome.items())),
    }
    (it / "label_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
