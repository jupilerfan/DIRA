# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Short replies: the cost estimate of a run, and for `status` one state and the latest
iteration."""

from __future__ import annotations

from pathlib import Path

from dira.core import read_json

JOB_USD = {"gpt-6-astra": (0.17, 0.40)}  # (labeler job, judge job): typical cost, varies by image


def estimate_usd(k: dict) -> float | None:
    """The typical cost of a run with constants `k`, when the labeler model has a known rate."""
    rates = JOB_USD.get(str(k.get("model")))
    if rates is None:
        return None
    epoch = int(k["iters_per_epoch"])
    judges = k["max_iters"] // epoch if epoch > 0 else 0
    return round(k["batch_size"] * k["max_iters"] * rates[0] + judges * rates[1], 2)


def run_state(exists: bool, running: bool, prog: dict) -> str:
    """An end mark wins over the lock: a worker holds the lock a moment after it writes one,
    and `run()` clears the marks. A run with a free lock and no end mark crashed."""
    if not exists:
        return "not_started"
    for key, state in (("finished", "done"), ("stopped", "stopped"), ("error", "failed")):
        if prog.get(key):
            return state
    return "running" if running else "crashed"


def latest(project) -> dict | None:
    """The last iteration with a trained model: its labels, CV F1, judge score and note, and
    what it cost."""
    rows = []
    for t, d in reversed(project.iterations()):  # the last two trained, newest first
        if (d / "cv.json").exists():
            rows.append((t, d, read_json(d / "cv.json")))
            if len(rows) == 2:
                break
    if not rows:
        return None
    t, d, cv = rows[0]
    before = rows[1][2].get("n_labels", 0) if len(rows) > 1 else 0
    judged = read_json(d / "judge.json", {})
    usd = sum(e.get("usd") or 0.0 for e in project.ledger_entries() if e.get("iteration") == t)
    return {
        "iteration": t,
        "labels_added": int(cv.get("n_labels") or 0) - int(before or 0),
        "n_labels": cv.get("n_labels"),
        "cv_f1": cv.get("cv_f1"),
        "mean_uncertainty": cv.get("mean_uncertainty"),
        "judge_score": judged.get("score"),
        "judge_note": judged.get("improve"),
        "usd": round(usd, 2),
    }


def next_step(state: str, trial: bool, outputs: list[str]) -> str:
    if state == "not_started":
        return "run(trial=true)"
    if state == "running":
        return "status(wait=true)"
    if state == "done":
        return (
            "show the big run and its cost, and on a yes call run()"
            if trial
            else ("summarize report.md" if outputs else "run() to resume")
        )
    if state == "failed":
        return "fix pipeline.py, then run(trial=true)" if trial else "run() to resume"
    return "run(trial=true)" if trial else "run() to resume"


def status_reply(name: str, root: Path, prog: dict, running: bool, log: list[str]) -> dict:
    from dira import export
    from dira.project import Project

    exists = (root / "project.json").exists()
    state = run_state(exists, running, prog)
    out: dict = {"run": name, "state": state}
    if not exists:
        return out | {"next": next_step(state, False, [])}
    project = Project(root)
    out_dir = Path(project.meta["out_dir"])
    outputs = [str(p) for p in (out_dir / f for f in export.FILES.values()) if p.exists()]
    out |= {
        "iteration": int(prog.get("iterations_done", 0)),
        "of": int(project.k["max_iters"]),
        "latest": latest(project),
        "usd": round(project.spent_usd(), 2),
    }
    if state in ("running", "crashed"):
        out["stage"] = prog.get("stage")
    if state in ("done", "stopped"):
        out["reason"] = prog.get("reason") or state
    if state == "failed":
        out["error"] = prog.get("error")
    if state in ("failed", "crashed"):
        out["log"] = log
    if outputs:
        out["outputs"] = outputs
    out["next"] = next_step(state, bool(project.snapshot.project.get("trial")), outputs)
    return out
