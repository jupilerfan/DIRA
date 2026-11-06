# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The train step: fit the pipeline's Trainer on the labels and predict the map, its class
probabilities and uncertainty."""

from __future__ import annotations

import json
import pickle  # nosec B403
import time

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from dira import domain
from dira.core import Trainer
from dira.model import CHUNK, Fitted
from dira.project import Project

MODEL = "model.pkl"
SUMMARY = "train.json"
_MODELS: dict[tuple[str, int], Fitted] = {}


def confidence_factor(conf: pd.Series, table: dict) -> np.ndarray:
    """Weight per label from its confidence string; anything unknown counts as medium."""
    return conf.where(conf.isin(table), "medium").map(table).to_numpy(np.float32)


def fit_model(
    trainer: Trainer, X: np.ndarray, y: np.ndarray, k: int, w: np.ndarray | None = None
) -> Fitted:
    X = np.asarray(X, dtype=np.float32)
    medians = np.nan_to_num(np.nanmedian(X, axis=0), nan=0.0).astype(np.float32)
    X = np.where(np.isnan(X), medians, X)
    present = np.unique(y)
    if len(present) == 1:
        return Fitted(None, present, medians, k)
    compact = np.searchsorted(present, y)
    bal = compute_sample_weight("balanced", compact)
    return Fitted(trainer.fit(X, compact, bal if w is None else bal * w), present, medians, k)


def trainer_for(project: Project) -> Trainer:
    trainer = project.pipeline.trainer
    if trainer is None:
        raise ValueError("the pipeline has no trainer: its run only labels")
    return trainer


def weights_for(project: Project, df: pd.DataFrame) -> np.ndarray | None:
    if "confidence" not in df:
        return None
    return confidence_factor(df["confidence"], dict(project.k["confidence_factor"]))


def model_for(project: Project, t: int | None = None) -> Fitted:
    t = project.iteration if t is None else t
    key = (str(project.root.resolve()), t)
    saved = project.it_dir(t) / MODEL
    if key not in _MODELS and saved.exists():
        _MODELS[key] = pickle.loads(saved.read_bytes())  # nosec B301
    if key not in _MODELS:
        df = pd.read_parquet(project.it_dir(t) / "labels.parquet")
        X = np.asarray(project.features()[df["unit"].to_numpy()], dtype=np.float32)
        _MODELS[key] = fit_model(
            trainer_for(project),
            X,
            df["label"].to_numpy(),
            len(project.pipeline.classes),
            weights_for(project, df),
        )
    return _MODELS[key]


def empty_map(project: Project) -> dict:
    """An iteration whose labelers all abstained or failed: no model, no map (-1 everywhere),
    so the samplers draw from an unmapped box."""
    pipeline = project.pipeline
    it = project.it_dir()
    project.active_labels().iloc[0:0].to_parquet(it / "labels.parquet", index=False)
    k = len(pipeline.classes)
    if project.tiled:
        tiles = project.domain_tiles()
        units = project.domain_units(tiles)
        n = len(units)
        empty = np.full((n, k), np.nan)
        domain.save(it, units, np.full(n, -1), np.full(n, np.nan), tiles, empty)
    else:
        n = pipeline.n_units
        domain.save(it, None, np.full(n, -1), np.full(n, np.nan), probs=np.full((n, k), np.nan))
    return summarize(project, 0, np.full(1, -1), np.full(1, np.nan), 0, {})


def train(project: Project) -> dict:
    """Fit the Trainer on every active label (the newest per unit) and predict the map: class
    probabilities, the class and the uncertainty of every unit with imagery."""
    pipeline, k = project.pipeline, len(project.pipeline.classes)
    df = project.active_labels().sort_values("unit")
    if len(df) == 0:
        return empty_map(project)
    it = project.it_dir()
    df.to_parquet(it / "labels.parquet", index=False)
    units, y = df["unit"].to_numpy(), df["label"].to_numpy()
    t0 = time.time()
    F = project.features()
    project.timing("features", project.iteration, t0)
    X = np.asarray(F[units], dtype=np.float32)
    model = fit_model(trainer_for(project), X, y, k, weights_for(project, df))
    _MODELS[(str(project.root.resolve()), project.iteration)] = model
    if project.tiled:
        map_class, unc, extra = map_domain(project, model, F)
        (it / MODEL).write_bytes(pickle.dumps(model))  # predicts tiles the map has not reached
        n_valid = int((map_class >= 0).sum())
    else:
        valid = pipeline.dataset.valid
        rows = np.arange(pipeline.n_units) if valid is None else np.flatnonzero(valid)
        P = model.predict_proba(F if valid is None else F[rows])
        map_class = np.full(pipeline.n_units, -1, dtype=np.int16)  # -1: no imagery, never mapped
        map_class[rows] = P.argmax(1)
        unc = np.full(pipeline.n_units, np.nan, dtype=np.float32)
        unc[rows] = 1.0 - P.max(1)
        probs = np.full((pipeline.n_units, k), np.nan, dtype=np.float16)
        probs[rows] = P
        domain.save(it, None, map_class, unc, probs=probs)
        extra = {}
        n_valid = len(rows)
    return summarize(project, len(df), map_class, unc, n_valid, extra)


def summarize(project: Project, n_labels: int, map_class, unc, n_valid: int, extra: dict) -> dict:
    """train.json: the label count, how much of the map changed since the last iteration (what
    the stop rule reads), the mean uncertainty and each class's share of the map."""
    t, classes = project.iteration, project.pipeline.classes
    prev = domain.changed(project.it_dir(t - 1), project.it_dir(t)) if t > 0 else None
    summary = {
        "iteration": t,
        "n_labels": int(n_labels),
        "changed": None if prev is None else round(prev, 4),
        "mean_uncertainty": None if n_valid == 0 else round(float(np.nanmean(unc)), 4),
        "class_shares": {
            c: round(float((map_class == i).sum() / max(n_valid, 1)), 4)
            for i, c in enumerate(classes)
        },
    } | extra
    (project.it_dir() / SUMMARY).write_text(json.dumps(summary, indent=1))
    return summary


def map_domain(project: Project, model: Fitted, F) -> tuple[np.ndarray, np.ndarray, dict]:
    """A tiled run's map: the model over the domain's units, chunk by chunk; saved beside
    domain.npy, with each tile's units per class."""
    from dira.tilestore import groups_of

    ds = project.pipeline.dataset
    tiles = project.domain_tiles()
    units = project.domain_units(tiles)
    ids, _, at_tile = ds.tile_lookup(units)
    groups = list(groups_of(at_tile))
    F.ensure([ids[j] for j, _ in groups])
    # tile by tile, so each tile's features load once; then in unit order
    units = np.concatenate([units[at] for _, at in groups] or [np.zeros(0, dtype=np.int64)])
    map_class = np.full(len(units), -1, dtype=np.int16)
    unc = np.full(len(units), np.nan, dtype=np.float32)
    n = len(units)
    k = len(project.pipeline.classes)
    probs = np.full((n, k), np.nan, dtype=np.float16)
    for i in range(0, n, CHUNK):  # units mapped so far, of how many, over how many tiles
        project.progress(mapped=[i, n], map_tiles=len(tiles))
        P = model.predict_proba(F[units[i : i + CHUNK]])
        map_class[i : i + CHUNK] = P.argmax(1)
        unc[i : i + CHUNK] = 1.0 - P.max(1)
        probs[i : i + CHUNK] = P
    project.progress(mapped=[n, n], map_tiles=len(tiles))
    order = np.argsort(units, kind="stable")
    units, map_class, unc, probs = units[order], map_class[order], unc[order], probs[order]
    counts = ds.class_counts(units, map_class, tiles, k)
    domain.save(project.it_dir(), units, map_class, unc, tiles, probs, counts)
    extra = {"domain_tiles": len(tiles), "domain_units": len(units)}
    return map_class, unc, extra
