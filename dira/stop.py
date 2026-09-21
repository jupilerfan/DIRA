# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stop rule: CV F1 and mean map uncertainty flat over the last three iterations and the judge
score stable over its last three verdicts (one per epoch), or budgets. With `early_stop` off
only the caps (labels, dollars, iterations) end a run."""

from __future__ import annotations

import json

from dira.core import read_json
from dira.project import Project

WINDOW = 3
KEYS = ("iteration", "n_labels", "cv_f1", "mean_uncertainty", "score")


def history(project: Project) -> list[dict]:
    rows = []
    for t, d in project.iterations():
        if not (d / "cv.json").exists():
            continue
        row = read_json(d / "cv.json")
        row["score"] = read_json(d / "judge.json", {}).get("score")
        rows.append({k: row.get(k) for k in KEYS})
    return rows


def _flat(values: list, tol: float) -> bool:
    vals = [v for v in values[-WINDOW:] if v is not None]
    return len(vals) == WINDOW and (max(vals) - min(vals)) < tol


def stop_check(project: Project) -> dict:
    k = project.k
    rows = history(project)
    n_labels = int(len(project.active_labels()))
    usd = project.spent_usd()
    t = len(rows)
    scores = [r["score"] for r in rows if r["score"] is not None]
    judged = int(k["iters_per_epoch"]) > 0
    out = {"stop": False, "reason": "", "iterations": t, "n_labels": n_labels, "usd": round(usd, 2)}
    if n_labels >= k["n_max"]:
        out |= {"stop": True, "reason": f"label budget {k['n_max']} reached"}
    elif k.get("usd_max") is not None and usd >= float(k["usd_max"]):
        out |= {"stop": True, "reason": f"USD budget {k['usd_max']} reached"}
    elif t >= k["max_iters"]:
        out |= {"stop": True, "reason": f"{k['max_iters']} iterations reached"}
    elif not k.get("early_stop", True):
        out["reason"] = "early stop off: the run goes to its iteration cap"
    elif scores[-2:] == [10, 10]:
        out |= {"stop": True, "reason": "judge scored 10 twice in a row"}
    elif t >= WINDOW + 1:
        f1_flat = _flat([r["cv_f1"] for r in rows], k["eps"])
        u_flat = _flat([r["mean_uncertainty"] for r in rows], k["eps"])
        judge_flat = not judged or _flat(scores, k["delta"])
        if f1_flat and u_flat and judge_flat:
            why = "metrics plateau and judge stable" if judged else "metrics plateau (no judge)"
            out |= {"stop": True, "reason": why}
        elif f1_flat and u_flat:
            out["reason"] = "metrics plateau but judge still moving"
        else:
            out["reason"] = "metrics still moving or CV degenerate"
    else:
        out["reason"] = f"needs {WINDOW + 1} iterations before the rule can fire"
    out["history"] = rows
    if rows:
        (project.it_dir(rows[-1]["iteration"]) / "stop.json").write_text(json.dumps(out, indent=1))
    return out
