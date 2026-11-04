# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stop rule: the map stopped changing (under `eps` of its units changed class, `WINDOW`
iterations in a row), or a cap on labels or iterations. With `early_stop` off only the caps end
a run. A pipeline without samplers stops once its sites are labeled, none of them open."""

from __future__ import annotations

import json

from dira.core import read_json
from dira.project import Project

WINDOW = 3
KEYS = ("iteration", "n_labels", "changed", "mean_uncertainty")


def history(project: Project) -> list[dict]:
    from dira.train import SUMMARY

    rows = []
    for t, d in project.iterations():
        labeled, trained = read_json(d / "label_summary.json"), read_json(d / SUMMARY)
        if labeled is None and trained is None:
            continue
        row = {"iteration": t, "n_labels": (labeled or {}).get("total_labels")} | (trained or {})
        rows.append({k: row.get(k) for k in KEYS})
    return rows


def stop_check(project: Project) -> dict:
    k = project.k
    rows = history(project)
    n_labels = int(len(project.active_labels()))
    t = len(rows)
    out = {"stop": False, "reason": "", "iterations": t, "n_labels": n_labels}
    recent = [r["changed"] for r in rows[-WINDOW:]]
    if n_labels >= k["n_max"]:
        out |= {"stop": True, "reason": f"label budget {k['n_max']} reached"}
    elif t >= k["max_iters"]:
        out |= {"stop": True, "reason": f"{k['max_iters']} iterations reached"}
    elif not project.pipeline.samplers and (n_open := len(project.memory().tasks("open"))):
        out["reason"] = f"{n_open} tasks are open: the next iteration labels them again"
    elif not project.pipeline.samplers:
        out |= {"stop": True, "reason": "the sites are labeled and no sampler picks more"}
    elif not project.pipeline.makes_map:
        out["reason"] = "no map: the run goes to its label or iteration cap"
    elif not k.get("early_stop", True):
        out["reason"] = "early stop off: the run goes to its iteration cap"
    elif len(recent) == WINDOW and None not in recent and max(recent) < k["eps"]:
        why = f"under {k['eps']:.0%} of the map changed for {WINDOW} iterations"
        out |= {"stop": True, "reason": why}
    else:
        out["reason"] = "the map is still changing"
    out["history"] = rows
    if rows:
        (project.it_dir(rows[-1]["iteration"]) / "stop.json").write_text(json.dumps(out, indent=1))
    return out
