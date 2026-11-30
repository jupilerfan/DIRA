# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point

from dira import Layout, config, domain, loop
from dira import labels as lab
from dira.dataset import place
from dira.run import Run
from tests.fixtures.parts import PIPELINE
from tests.fixtures.world import write_project

LABELERS = 12
ADVANCED = {"timeout_s": 60}


def make_project_dir(project_dir: Path, world: Path, **project):
    cfg = write_project(project_dir, world, LABELERS, 3)
    cfg.pipeline_path.write_text(PIPELINE)
    config.save(project_dir, project=project, advanced=ADVANCED)
    return config.load(cfg.project_dir)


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


def cell(ds, u: int) -> tuple[float, float]:
    lon, lat = place(*Layout.over(ds.crs, ds.bounds, 10.0).places([u])[0])
    return lon, lat


def label_rows(places, labels, classes, iteration: int = 0) -> pd.DataFrame:
    rows = [
        {
            "id": f"j{iteration}_{i:02d}/d1",
            "geometry": Point(float(x[0]), float(x[1])),
            "label": classes[int(c)],
            "note": None,
            "attributes": "{}",
            "job": f"j{iteration}_{i:02d}",
            "iteration": iteration,
            "made_at": "2026-11-25T00:00:00",
        }
        for i, (x, c) in enumerate(zip(places, labels))
    ]
    return pd.DataFrame(rows, columns=lab.COLUMNS)


def fabricate(p: Run, n_disagreements: int, places=None) -> pd.DataFrame:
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
    df = label_rows([place(*x) for x in places], labels, pipeline.classes)
    lab.save(p.root / lab.FILE, df)
    it = p.it_dir(0)
    predicted = labels.copy()
    predicted[:n_disagreements] = (labels[:n_disagreements] + 1) % k
    probs = rng.dirichlet(np.ones(k), len(pixels))
    probs[rows] = np.eye(k)[predicted] * 0.7 + 0.3 / k
    domain.save(it, pixels, probs.argmax(1), 1 - probs.max(1), probs)
    (it / "train.json").write_text(json.dumps({"iteration": 0, "n_labels": n}))
    return df
