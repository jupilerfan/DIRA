# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The train step: fit the pipeline's Trainer on the labels and predict the map over the
iteration's windows: its class probabilities and uncertainty."""

from __future__ import annotations

import json
import pickle  # nosec B403
import time

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from dira import domain
from dira.core import Encoder, Trainer
from dira.model import Fitted
from dira.project import Project

MODEL = "model.pkl"
SUMMARY = "train.json"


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


def encoder_of(project: Project) -> Encoder:
    encoder = project.pipeline.encoder
    if encoder is None:
        raise ValueError("the pipeline has no encoder: its run only labels")
    return encoder


def weights_for(project: Project, df: pd.DataFrame) -> np.ndarray | None:
    if "confidence" not in df:
        return None
    return confidence_factor(df["confidence"], dict(project.settings["confidence_factor"]))


_POINTS: dict[tuple[str, int], np.ndarray] = {}  # 1 x 1 encodings of labels off the windows


def label_features(project: Project, df: pd.DataFrame) -> np.ndarray:
    """(n, d) features at each label's map pixel: its window's kept features when that window
    is encoded, else a 1 x 1 encoding; NaN rows for labels off the map."""
    encoder, lay, root = encoder_of(project), project.layout, project.root
    flat = lay.pixels(df["lon"].to_numpy(), df["lat"].to_numpy())
    kept = np.array(
        [f >= 0 and domain.feature_path(root, lay.window_of(f)).exists() for f in flat], bool
    )
    rows: dict[int, np.ndarray] = {}
    if kept.any():
        X = domain.Features(root, lay, flat[kept])[np.arange(int(kept.sum()))]
        rows = dict(zip(np.flatnonzero(kept).tolist(), X))
    for i in np.flatnonzero(~kept & (flat >= 0)).tolist():
        key = (str(root), int(flat[i]))
        if key not in _POINTS:
            r, c = divmod(int(flat[i]), lay.width)
            _POINTS[key] = np.asarray(encoder.encode(r, c, 1, 1), dtype=np.float32).ravel()
        rows[i] = _POINTS[key]
    d = len(next(iter(rows.values()))) if rows else 1
    out = np.full((len(df), d), np.nan, dtype=np.float32)
    for i, v in rows.items():
        out[i] = v
    return out


def empty_map(project: Project) -> dict:
    """An iteration whose labelers all abstained or failed: no model and an empty map, so the
    samplers pick as before any map."""
    it = project.it_dir()
    project.active_labels().iloc[0:0].to_parquet(it / "labels.parquet", index=False)
    k = len(project.pipeline.classes)
    z = np.zeros(0)
    domain.save(it, z.astype(np.int64), z.astype(np.int16), z, np.zeros((0, k)))
    return summarize(project, 0, np.full(1, -1), np.full(1, np.nan), 0, {})


def windows_of(project: Project) -> list[tuple[int, int, int, int]]:
    """The encoder's windows for this iteration, each one of the layout's."""
    encoder = encoder_of(project)
    allowed = set(project.layout.windows())
    picked = encoder.windows(project.iteration, project.rng(5))
    got = [(int(a), int(b), int(c), int(d)) for a, b, c, d in picked]
    bad = [w for w in got if w not in allowed]
    if bad:
        raise ValueError(f"{type(encoder).__name__}.windows gave {bad[0]}, not a layout window")
    return list(dict.fromkeys(got))


def train(project: Project) -> dict:
    """Fit the Trainer on every active label (the newest per place) and predict the map over
    this iteration's windows: class probabilities, the class and the uncertainty of every pixel
    with imagery."""
    pipeline, k = project.pipeline, len(project.pipeline.classes)
    df = project.active_labels()
    if len(df) == 0:
        return empty_map(project)
    it = project.it_dir()
    t0 = time.time()
    windows = windows_of(project)
    for i, w in enumerate(windows):  # encode first: labels inside the windows read them after
        project.progress(mapped=[i, len(windows)], map_windows=len(windows))
        domain.encode_window(project.root, pipeline.encoder, w)
    project.timing("features", project.iteration, t0)
    X = label_features(project, df)
    ok = ~np.isnan(X).all(1)  # a label off the map or without imagery trains nothing
    if not ok.any():  # e.g. every label carried over from another region
        return empty_map(project)
    df = df[ok]
    df.to_parquet(it / "labels.parquet", index=False)
    model = fit_model(
        trainer_for(project), X[ok], df["label"].to_numpy(), k, weights_for(project, df)
    )
    (it / MODEL).write_bytes(pickle.dumps(model))  # `predict` maps the rest of the layout with it
    pix, probs = [np.zeros(0, dtype=np.int64)], [np.zeros((0, k), dtype=np.float16)]
    for w in windows:  # one window's features in memory at a time
        px, F = domain.window_features(project.root, pipeline.encoder, w)
        pix.append(px)
        probs.append(model.predict_proba(F).astype(np.float16))
        del F
    pixels, P = np.concatenate(pix), np.concatenate(probs)
    project.progress(mapped=[len(windows), len(windows)], map_windows=len(windows))
    order = np.argsort(pixels, kind="stable")
    pixels, P = pixels[order], P[order]
    map_class = P.argmax(1).astype(np.int16)
    unc = (1.0 - P.max(1).astype(np.float32)).astype(np.float32)
    domain.save(it, pixels, map_class, unc, P)
    extra = {
        "windows": len(windows),
        "pixels": int(len(pixels)),
        "skipped_labels": int((~ok).sum()),
    }
    return summarize(project, len(df), map_class, unc, len(pixels), extra)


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
