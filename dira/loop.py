# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from dira import export as _export
from dira import labels as lab
from dira.agents import unit_server
from dira.config import Config
from dira.label import PICKS, label, picks_of
from dira.run import DONE, Run
from dira.sample import sample
from dira.train import train

WINDOW = 3


def create(root: Path, cfg: Config) -> None:
    p = Run.create(root, cfg)
    brief = cfg.project_dir / "BRIEF.md"
    if brief.exists():
        text = brief.read_text(encoding="utf-8")
    else:
        desc = str(cfg.project.get("description", "")).strip()
        text = f"{desc}\n\nClasses: {'; '.join(p.meta['classes'])}.".strip()
    (p.root / "BRIEF.md").write_text(text, encoding="utf-8")
    prior = cfg.project.get("continue_from")
    if prior:
        try:
            import_run(p, Path(str(prior)).expanduser())
        except Exception:
            shutil.rmtree(p.root, ignore_errors=True)  # Windows keeps the run.lock start holds
            raise


def import_run(run: Run, donor: Path) -> dict:
    from dira.run import is_run

    if not is_run(donor):
        raise ValueError(f"continue_from {donor}: not a run")
    d = Run(donor)
    if run.meta["classes"] != d.meta["classes"]:
        raise ValueError(f"continue_from {donor}: classes differ from this run's")
    rows = d.labels()
    if not rows["label"].notna().any():
        raise ValueError(f"continue_from {donor}: no labels")
    rows = rows.assign(iteration=0, job=[f"{donor.name}:{j}" for j in rows["job"]])
    rows["id"] = [f"{donor.name}:{i}" for i in rows["id"]]
    lab.append(run.root / lab.FILE, rows)
    return {"donor": str(donor), "n": int(rows["label"].notna().sum())}


def stop_check(run: Run) -> dict:
    settings, t = run.settings, run.iteration
    rows = run.history()
    n_labels = int(run.labels()["label"].notna().sum())
    out = {"stop": False, "reason": "", "iterations": t, "n_labels": n_labels, "history": rows}
    recent = [r["changed"] for r in rows[-WINDOW:]]
    if t >= settings["max_iters"]:
        out |= {"stop": True, "reason": f"{settings['max_iters']} iterations reached"}
    elif (
        run.pipeline.makes_map
        and settings["early_stop"]
        and len(recent) == WINDOW
        and None not in recent
        and max(recent) < settings["eps"]
    ):
        why = f"under {settings['eps']:.0%} of the map changed for {WINDOW} iterations"
        out |= {"stop": True, "reason": why}
    return out


def stage(run: Run, name: str) -> None:
    run.progress(
        iteration=run.iteration, stage=name, finished=False, started=time.time(), mapped=None
    )


def iterate(run: Run) -> dict:
    t = run.iteration
    out: dict = {"iteration": t, "stop": stop_check(run)}
    if not out["stop"]["stop"]:
        if not (run.it_dir() / PICKS).exists():
            stage(run, "sample")
            out["sample"] = sample(run)
        if not picks_of(run):
            out["stop"] |= {"stop": True, "reason": "the samplers picked nothing"}
    if out["stop"]["stop"]:
        (run.it_dir() / "stop.json").write_text(json.dumps(out["stop"], indent=1), encoding="utf-8")
        return out
    stage(run, "label")
    out["label"] = label(run)
    if run.pipeline.makes_map:
        stage(run, "train")
        out["train"] = train(run)
    run.progress(iteration=t, stage="export", started=time.time(), mapped=None)
    out["export"] = _export.export(run, t)
    (run.it_dir() / DONE).write_text(
        json.dumps({"iteration": t, "t": time.time()}), encoding="utf-8"
    )
    run.meta["iteration"] = t + 1
    run.save()
    return out


def run(run: Run, iters: int) -> list[dict]:
    log = []
    reason = f"{iters} iterations done"
    run.progress(finished=False, stopped=False, error=None)
    unit_server.server_for(run)
    for _ in range(iters):
        r = iterate(run)
        log.append(r)
        if r["stop"]["stop"]:
            reason = r["stop"]["reason"]
            break
    run.progress(finished=True, reason=reason, stage="done")
    return log
