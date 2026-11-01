# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Short replies for `status`: one state and the latest iteration."""

from __future__ import annotations

from pathlib import Path

from dira.core import read_json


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
    """The last iteration with a trained model: its labels, how much of the map changed, and
    what its jobs used."""
    from dira.train import SUMMARY

    rows = []
    for t, d in reversed(project.iterations()):  # the last two trained, newest first
        if (d / SUMMARY).exists():
            rows.append((t, d, read_json(d / SUMMARY)))
            if len(rows) == 2:
                break
    if not rows:
        return None
    t, d, summary = rows[0]
    before = rows[1][2].get("n_labels", 0) if len(rows) > 1 else 0
    mine = [e for e in project.ledger_entries() if e.get("iteration") == t]
    return {
        "iteration": t,
        "labels_added": int(summary.get("n_labels") or 0) - int(before or 0),
        "n_labels": summary.get("n_labels"),
        "changed": summary.get("changed"),
        "mean_uncertainty": summary.get("mean_uncertainty"),
        "tokens": project.tokens(t),
        "usd": round(sum(e.get("usd") or 0.0 for e in mine), 2),
    }


def next_step(state: str, trial: bool, outputs: list[str]) -> str:
    if state == "not_started":
        return "run(trial=true)"
    if state == "running":
        return "status(wait=true)"
    if state == "done":
        return (
            "show the trial's labels and map, and on a yes call run()"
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
        "tokens": project.tokens(),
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
