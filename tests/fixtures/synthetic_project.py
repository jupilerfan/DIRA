# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A project on the demo world with a fabricated iteration 0, for tests of sampling and the
validity mask that need a map without running agents."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from dira import config, loop
from dira.agents.runner import Result
from dira.memory import Memory
from dira.project import Project
from tests.conftest import make_project_dir


def project(
    tmp_path, world, advanced: dict | None = None, runner: dict | None = None, **project_keys
) -> Project:
    cfg = make_project_dir(tmp_path / "dira", world, **project_keys)
    if advanced or runner:
        config.save(cfg.project_dir, advanced=advanced or {}, runner=runner or {})
        cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    return Project(cfg.run_root)


def fabricate(p: Project, n_mistakes: int, units=None) -> pd.DataFrame:
    """Iteration 0 as if labeled and trained: 20 labels in three tiles (or one at each of
    `units`), an oof table with `n_mistakes` confident disagreements, a map and an uncertainty
    field."""
    rng = np.random.default_rng(0)
    pipeline = p.pipeline
    k = len(pipeline.classes)
    tiles = [str(t) for t in p.rng(salt=0).permutation(p.train_tiles)[:3]]
    if units is None:
        units = rng.choice(pipeline.dataset.units_of_tiles(tiles), 20, replace=False)
    units = np.asarray(units)
    n = len(units)
    labels = rng.integers(0, k, n)
    df = pd.DataFrame(
        {
            "unit": units,
            "label": labels,
            "confidence": "high",
            "reason": "",
            "iteration": 0,
            "dropped": False,
            "job": [f"j0_{i:02d}" for i in range(n)],
        }
    )
    p.write_labels(df)
    it = p.it_dir(0)
    df.to_parquet(it / "labels.parquet", index=False)
    predicted = labels.copy()
    predicted[:n_mistakes] = (labels[:n_mistakes] + 1) % k
    oof = {"unit": units, "label": labels, "predicted": predicted}
    pd.DataFrame(oof | {"confidence": np.linspace(0.9, 0.5, n)}).to_parquet(it / "oof.parquet")
    np.save(it / "map_class.npy", rng.integers(0, k, pipeline.n_units).astype(np.int16))
    np.save(it / "uncertainty.npy", rng.random(pipeline.n_units).astype(np.float32))
    (it / "cv.json").write_text(json.dumps({"per_class_f1": {c: 0.5 for c in pipeline.classes}}))
    return df


def write_history(p: Project, rows) -> None:
    """One cv.json per iteration from `(cv_f1, mean_uncertainty, score)` rows, plus judge.json
    where the score is not None; earlier files go, so a call is the whole history."""
    for _, d in p.iterations():
        for f in ("cv.json", "judge.json"):
            (d / f).unlink(missing_ok=True)
    for t, (f1, unc, score) in enumerate(rows):
        d = p.it_dir(t)
        cv = {"iteration": t, "n_labels": 10 * (t + 1), "cv_f1": f1, "mean_uncertainty": unc}
        (d / "cv.json").write_text(json.dumps(cv))
        if score is not None:
            (d / "judge.json").write_text(json.dumps({"iteration": t, "score": score}))


def fake_iteration(project: Project, t: int, units, labels, dropped=()) -> None:
    it = project.it_dir(t)
    df = pd.DataFrame({"unit": units, "label": labels})
    df[~df["unit"].isin(dropped)].to_parquet(it / "labels.parquet", index=False)
    rng = np.random.default_rng(t)
    np.save(it / "map_class.npy", rng.integers(0, 4, project.meta["n_units"]).astype(np.int16))


STAGES = (("seed", 0, 0.1), ("label", 0, 20), ("features", 20, 20.2), ("train", 20, 21))
STAGES += (("judge", 21, 30), ("next", 30, 30.5))


def fabricate_run(p: Project, t0: float = 1_700_000_000.0) -> None:
    """Iteration 0's run files that `fabricate` leaves out: head timings, one labeler job with
    its tool log, the judge job, and a memory with a labeled seed, a note, a verdict, an explore
    task."""
    with (p.root / "timing.jsonl").open("a") as f:
        for name, a, b in STAGES:
            f.write(json.dumps({"name": name, "iteration": 0, "t0": t0 + a, "t1": t0 + b}) + "\n")
    it = p.it_dir(0)

    def result(d: Path, a: float, b: float, data: dict, usd: float) -> None:
        d.mkdir(parents=True, exist_ok=True)
        res = Result(True, data, cost_usd=usd, wall_s=b - a, attempts=1, model="m")
        res.t_start, res.t_end = t0 + a, t0 + b
        (d / "result.json").write_text(json.dumps(asdict(res)))

    job = it / "runs" / "label" / "j0_00"
    result(job, 1, 19, {"label": "forest", "confidence": "high", "reason": "green"}, 0.1)
    with (job / "tools.jsonl").open("w") as f:
        for tool, at, ms in (("read_memory", 4, 5), ("claim_task", 6, 1), ("read", 9, 40)):
            f.write(json.dumps({"t": t0 + at, "tool": tool, "dur_ms": ms}) + "\n")
    result(it / "runs" / "judge", 22, 29, {"score": 5, "improve": "x", "views": []}, 0.2)
    m = Memory(p.root)
    tid = m.add("label", "1/1/1", "seed", 0, unit=650, meta={"tile": "r0c1"})
    m.pick([tid], "j0_00")
    m.done(tid, "j0_00", "label: forest (high). green")
    m.add("note", "1/1", "j0_00", 0, "green is forest")
    m.add("judge", "", "judge", 0, "score 5/10. improve: x", meta={"score": 5})
    m.add("explore", "2", "judge", 1, "find water", meta={"view": "2"})
