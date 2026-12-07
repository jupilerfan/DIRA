# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict

import numpy as np
import pandas as pd

from dira import domain
from dira import labels as lab
from dira.dataset import place
from dira.label import PICKS
from dira.run import Run
from dira.samplers import SampleContext, fill


def last_map(run: Run):
    if not run.pipeline.makes_map:
        return None
    done = [(t, d) for t, d in run.mapped() if t < run.iteration]
    if not done:
        return None
    m = run.current_map(done[-1][0])
    return m if len(m) else None


def sample_labels(run: Run, m) -> pd.DataFrame:
    df = lab.labeled(run.labels(), run.pipeline.classes)
    df["lon"] = [g.centroid.x for g in df["geometry"]]
    df["lat"] = [g.centroid.y for g in df["geometry"]]
    df["row"] = -1 if m is None else m.rows(df["lon"].to_numpy(), df["lat"].to_numpy())
    return df


def context(run: Run, m=None) -> SampleContext:
    return SampleContext(
        dataset=run.pipeline.dataset,
        region=run.pipeline.region,
        unit_m=run.pipeline.unit_m,
        places=None if m is None else m.places,
        predicted_probs=None if m is None else m.probs,
        features=None if m is None else domain.Features(run.root, run.layout, m.pixels),
        rng=run.rng(salt=4),
        labels=sample_labels(run, m),
        run=run,
    )


def sample(run: Run) -> dict:
    t, it = run.iteration, run.it_dir()
    m = last_map(run)
    ctx = context(run, m)
    returned: dict[str, int] = {}
    picks = fill(run.pipeline.samplers, ctx, int(run.settings["batch_size"]), returned)
    (it / PICKS).write_text(json.dumps([asdict(p) for _, p in picks], indent=1), encoding="utf-8")
    labeled = {place(a, b) for a, b in zip(ctx.labels["lon"], ctx.labels["lat"])}
    out = {
        "iteration": t,
        "picks": len(picks),
        "by_sampler": dict(Counter(name for name, _ in picks)),
        "returned": returned,
        "relabel": sum(1 for _, p in picks if place(p.lon, p.lat) in labeled),
    }
    if m is not None and picks:
        f = np.array([[p.lon, p.lat] for _, p in picks], dtype=np.float64)
        rows = m.rows(f[:, 0], f[:, 1])
        got = np.where(rows >= 0, m.map_class[np.maximum(rows, 0)], -1)
        out["by_class"] = {
            run.pipeline.classes[c]: int(n)
            for c, n in zip(*np.unique(got[got >= 0], return_counts=True))
        }
    (it / "sample.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
