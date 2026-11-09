# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stop rule: the map stopped changing (under `eps` of the pixels mapped in both iterations
changed class, `WINDOW` iterations in a row), or a cap on labels or iterations. With
`early_stop` off only the caps end a run. Any run also stops when its samplers return no pick
and no task is open (`ran_out`); picks DIRA cannot use, such as places without imagery, keep it
going to a cap."""

from __future__ import annotations

import json

from dira.core import read_json
from dira.run import Run

WINDOW = 3
KEYS = ("iteration", "n_labels", "changed", "mean_uncertainty")


def history(run: Run) -> list[dict]:
    from dira.train import SUMMARY

    rows = []
    for t, d in run.iterations():
        labeled, trained = read_json(d / "label_summary.json"), read_json(d / SUMMARY)
        if labeled is None and trained is None:
            continue
        row = {"iteration": t, "n_labels": (labeled or {}).get("total_labels")} | (trained or {})
        rows.append({k: row.get(k) for k in KEYS})
    return rows


def stop_check(run: Run) -> dict:
    settings = run.settings
    rows = history(run)
    n_labels = int(len(run.active_labels()))
    t = len(rows)
    out = {"stop": False, "reason": "", "iterations": t, "n_labels": n_labels}
    recent = [r["changed"] for r in rows[-WINDOW:]]
    if n_labels >= settings["n_max"]:
        out |= {"stop": True, "reason": f"label budget {settings['n_max']} reached"}
    elif t >= settings["max_iters"]:
        out |= {"stop": True, "reason": f"{settings['max_iters']} iterations reached"}
    elif not run.pipeline.makes_map:
        out["reason"] = "no map: the run goes on until its samplers pick nothing or a cap"
    elif not settings.get("early_stop", True):
        out["reason"] = "early stop off: the run goes to its iteration cap"
    elif len(recent) == WINDOW and None not in recent and max(recent) < settings["eps"]:
        why = f"under {settings['eps']:.0%} of the map changed for {WINDOW} iterations"
        out |= {"stop": True, "reason": why}
    else:
        out["reason"] = "the map is still changing"
    out["history"] = rows
    if rows:
        (run.it_dir(rows[-1]["iteration"]) / "stop.json").write_text(json.dumps(out, indent=1))
    return out


def ran_out(run: Run, out: dict, sampled: dict, t: int) -> dict:
    """Iteration `t`'s stop check `out` after its sample step `sampled`: the run stops when its
    samplers returned no pick and no task is open, as nothing is left to label."""
    if any(sampled["returned"].values()) or run.memory().tasks("open"):
        return out
    out = out | {"stop": True, "reason": "the samplers returned no pick and no task is open"}
    (run.it_dir(t) / "stop.json").write_text(json.dumps(out, indent=1))
    return out
