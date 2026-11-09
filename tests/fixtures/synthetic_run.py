# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A run on the demo world with a fabricated iteration 0, for tests of sampling and export
that need a map without running agents."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from dira import config, domain, loop
from dira.agents.runner import AgentJobResult
from dira.core import place
from dira.memory import Memory
from dira.run import Run
from tests.conftest import make_project_dir


def make_run(
    tmp_path,
    world,
    advanced: dict | None = None,
    runner: dict | None = None,
    labeler: dict | None = None,
    sampler: dict | None = None,
    **project_keys,
) -> Run:
    cfg = make_project_dir(tmp_path / "dira", world, **project_keys)
    if advanced or runner or labeler or sampler:
        sections = {"advanced": advanced, "runner": runner, "labeler": labeler, "sampler": sampler}
        config.save(cfg.project_dir, **{s: v or {} for s, v in sections.items()})
        cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    return Run(cfg.run_root)


def fabricate(p: Run, n_disagreements: int, places=None) -> pd.DataFrame:
    """Iteration 0 as if labeled and trained over every window: 20 labels at random map pixels
    (or one at each of `places`), a map that disagrees with the first `n_disagreements` labels, and
    an uncertainty field."""
    rng = np.random.default_rng(0)
    pipeline = p.pipeline
    k = len(pipeline.classes)
    parts = [domain.window_features(p.root, pipeline.encoder, w) for w in p.layout.windows()]
    pixels = np.sort(np.concatenate([px for px, _ in parts]))
    if places is None:
        rows = np.sort(rng.choice(len(pixels), 20, replace=False))
        places = p.layout.places(pixels[rows])
    places = np.asarray(places, dtype=np.float64).reshape(-1, 2)
    rows = domain.rows_of(pixels, p.layout.pixels(places[:, 0], places[:, 1]))
    n = len(places)
    labels = rng.integers(0, k, n)
    df = pd.DataFrame(
        {
            "lon": [place(*x)[0] for x in places],
            "lat": [place(*x)[1] for x in places],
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
    predicted[:n_disagreements] = (labels[:n_disagreements] + 1) % k
    probs = rng.dirichlet(np.ones(k), len(pixels))
    probs[rows] = np.eye(k)[predicted] * 0.7 + 0.3 / k
    domain.save(it, pixels, probs.argmax(1), 1 - probs.max(1), probs)
    (it / "train.json").write_text(json.dumps({"iteration": 0, "n_labels": n}))
    return df


def write_history(p: Run, rows) -> None:
    """One train.json per iteration from `changed` values (the share of the map that changed);
    earlier files go, so a call is the whole history."""
    for _, d in p.iterations():
        (d / "train.json").unlink(missing_ok=True)
    for t, changed in enumerate(rows):
        row = {"iteration": t, "n_labels": 10 * (t + 1), "changed": changed}
        (p.it_dir(t) / "train.json").write_text(json.dumps(row))


STAGES = (("first", 0, 0.1), ("label", 0, 20), ("features", 20, 20.2), ("train", 20, 21))
STAGES += (("sample", 21, 30), ("next", 30, 30.5))


def fabricate_run(p: Run, t0: float = 1_700_000_000.0) -> None:
    """Iteration 0's run files that `fabricate` leaves out: head timings, one labeler job with
    its tool log, a sampler's ask job, and a memory with a labeled task, a note and a region
    task."""
    with (p.root / "timing.jsonl").open("a") as f:
        for name, a, b in STAGES:
            f.write(json.dumps({"name": name, "iteration": 0, "t0": t0 + a, "t1": t0 + b}) + "\n")
    it = p.it_dir(0)

    def result(d: Path, a: float, b: float, data: dict, usd: float) -> None:
        d.mkdir(parents=True, exist_ok=True)
        res = AgentJobResult(True, data, cost_usd=usd, wall_s=b - a, attempts=1, model="m")
        res.t_start, res.t_end = t0 + a, t0 + b
        (d / "result.json").write_text(json.dumps(asdict(res)))

    job = it / "runs" / "label" / "j0_00"
    result(job, 1, 19, {"label": "forest", "confidence": "high", "reason": "green"}, 0.1)
    with (job / "tools.jsonl").open("w") as f:
        for tool, at, ms in (("read_memory", 4, 5), ("pin", 6, 1), ("read", 9, 40)):
            f.write(json.dumps({"t": t0 + at, "tool": tool, "dur_ms": ms}) + "\n")
    result(it / "runs" / "ask" / "a0_00", 22, 29, {"tasks": []}, 0.2)
    m = Memory(p.root)
    lon, lat = p.layout.places([650])[0]
    tid = m.add("label", "1/1/1", "LeastSure", 0, at=(lon, lat))
    m.claim(tid, "j0_00")
    m.done(tid, "j0_00", "label: forest (high). green")
    m.add("note", "1/1", "j0_00", 0, "green is forest")
    m.add("label", "2", "Asker", 1, meta={"hint": "find water"})
