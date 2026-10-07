# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Block-grouped cross-validation, out-of-fold mistakes, and the full map with uncertainty."""

from __future__ import annotations

import json
import pickle  # nosec B403
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from dira import domain
from dira.core import Trainer
from dira.model import CHUNK, Fitted, despeckle_3x3, despeckle_sparse
from dira.project import Project

MODEL = "model.pkl"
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


def _macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, average="macro", labels=labels, zero_division=0))


def cross_validate(
    trainer: Trainer,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    k: int,
    n_splits: int = 5,
    seed: int = 0,
    w: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    """Returns the CV summary and out-of-fold probabilities (n, k).

    With no held-out fold possible the summary is flagged degenerate, `f1` is None so the stop
    rule cannot fire on it, and the probabilities are in-sample.
    """
    n = len(y)
    classes = np.unique(y)
    n_splits = int(min(n_splits, len(np.unique(groups))))
    fold_f1: list[float] = []
    oof = np.full((n, k), np.nan, dtype=np.float32)
    if n >= 4 and len(classes) >= 2 and n_splits >= 2:
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds = list(splitter.split(X, y, groups))
        except ValueError:
            folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
        for tr, va in folds:
            if len(np.unique(y[tr])) < 2 or len(va) == 0:
                continue
            wt = None if w is None else w[tr]
            oof[va] = fit_model(trainer, X[tr], y[tr], k, wt).predict_proba(X[va])
            fold_f1.append(_macro_f1(y[va], oof[va].argmax(1), np.unique(y[va])))
    scored = ~np.isnan(oof[:, 0])
    if not fold_f1 or scored.sum() < 2:
        oof = fit_model(trainer, X, y, k, w).predict_proba(X)
        reason = f"{n} labels, {len(classes)} classes, {len(np.unique(groups))} tiles"
        cv = {"n_splits": 0, "fold_f1": [], "f1": None, "degenerate": True, "reason": reason}
        return cv | {"f1_in_sample": _macro_f1(y, oof.argmax(1), classes)}, oof
    per_class = f1_score(
        y[scored], oof[scored].argmax(1), average=None, labels=classes, zero_division=0
    )
    cv = {
        "n_splits": len(fold_f1),
        "fold_f1": fold_f1,
        "f1": float(np.mean(fold_f1)),
        "degenerate": False,
        "reason": "",
        "per_class_f1": {int(c): float(v) for c, v in zip(classes, per_class)},
    }
    return cv, oof


def mistakes(oof: pd.DataFrame) -> pd.DataFrame:
    """Rows of the oof table where the model disagrees with the label, most confident first."""
    m = oof[(oof["predicted"] != oof["label"]) & np.isfinite(oof["confidence"])]
    return m.sort_values("confidence", ascending=False).reset_index(drop=True)


def trainer_for(project: Project) -> Trainer:
    return project.pipeline.trainer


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
    """An iteration whose labelers all abstained or failed: no student, no map (-1 everywhere),
    so the judge scores an empty map and the sampler draws from an unmapped box."""
    pipeline = project.pipeline
    it = project.it_dir()
    df = project.active_labels().iloc[0:0]
    df.to_parquet(it / "labels.parquet", index=False)
    pd.DataFrame({"unit": [], "label": [], "predicted": [], "confidence": []}).to_parquet(
        it / "oof.parquet", index=False
    )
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
    summary = {
        "iteration": project.iteration,
        "n_labels": 0,
        "n_tiles": 0,
        "cv_f1": None,
        "f1_in_sample": None,
        "degenerate": True,
        "reason": "no labels",
        "n_splits": 0,
        "per_class_f1": {},
        "n_mistakes": 0,
        "mean_confidence_factor": None,
        "mean_uncertainty": None,
        "class_shares": {c: 0.0 for c in pipeline.classes},
    }
    (it / "cv.json").write_text(json.dumps(summary, indent=1))
    return summary


def train(project: Project) -> dict:
    pipeline, k = project.pipeline, len(project.pipeline.classes)
    df = project.active_labels().sort_values("unit").drop_duplicates("unit", keep="last")
    if len(df) == 0:
        return empty_map(project)
    it = project.it_dir()
    df.to_parquet(it / "labels.parquet", index=False)
    units, y = df["unit"].to_numpy(), df["label"].to_numpy()
    t0 = time.time()
    F = project.features()
    project.timing("features", project.iteration, t0)
    X = np.asarray(F[units], dtype=np.float32)
    groups = pipeline.dataset.tile_index(units)  # cross-validation folds whole tiles
    w = weights_for(project, df)
    cv, oof = cross_validate(
        trainer_for(project), X, y, groups, k, seed=int(project.k["seed"]), w=w
    )
    oof_df = pd.DataFrame(
        {"unit": units, "label": y, "predicted": oof.argmax(1), "confidence": oof.max(1)}
    )
    oof_df.to_parquet(it / "oof.parquet", index=False)
    model = fit_model(trainer_for(project), X, y, k, w)
    _MODELS[(str(project.root.resolve()), project.iteration)] = model
    if project.tiled:
        map_class, unc, extra = map_domain(project, model, F)
        (it / MODEL).write_bytes(pickle.dumps(model))
        n_valid = int((map_class >= 0).sum())
    else:
        valid = pipeline.dataset.valid
        rows = np.arange(pipeline.n_units) if valid is None else np.flatnonzero(valid)
        P = model.predict_proba(F if valid is None else F[rows])
        map_class = np.full(pipeline.n_units, -1, dtype=np.int16)  # -1: no imagery, never mapped
        map_class[rows] = P.argmax(1)
        map_class = despeckle_3x3(map_class, int(pipeline.dataset.side))
        unc = np.full(pipeline.n_units, np.nan, dtype=np.float32)
        unc[rows] = 1.0 - P.max(1)
        probs = np.full((pipeline.n_units, k), np.nan, dtype=np.float16)
        probs[rows] = P
        domain.save(it, None, map_class, unc, probs=probs)
        extra = {}
        n_valid = len(rows)
    classes = pipeline.classes
    per_class = {classes[int(c)]: round(v, 3) for c, v in cv.get("per_class_f1", {}).items()}
    summary = {
        "iteration": project.iteration,
        "n_labels": int(len(df)),
        "n_tiles": int(len(np.unique(groups))),
        "cv_f1": None if cv["f1"] is None else round(cv["f1"], 4),
        "f1_in_sample": cv.get("f1_in_sample"),
        "degenerate": cv["degenerate"],
        "reason": cv["reason"],
        "n_splits": cv["n_splits"],
        "per_class_f1": per_class,
        "n_mistakes": int(len(mistakes(oof_df))),
        "mean_confidence_factor": None if w is None else round(float(w.mean()), 4),
        "mean_uncertainty": round(float(np.nanmean(unc)), 4),
        "class_shares": {
            pipeline.classes[i]: round(float((map_class == i).sum() / max(n_valid, 1)), 4)
            for i in range(k)
        },
    } | extra
    (it / "cv.json").write_text(json.dumps(summary, indent=1))
    return summary


def map_domain(project: Project, model: Fitted, F) -> tuple[np.ndarray, np.ndarray, dict]:
    """A tiled run's map: the model over the domain's units, chunk by chunk, despeckled as the
    dense map is; saved beside domain.npy, with each tile's units per class."""
    from dira.tiles import as_tiled, groups_of

    ds = as_tiled(project.pipeline.dataset)
    tiles = project.domain_tiles()
    units = project.domain_units(tiles)
    groups = list(groups_of(ds.tile_index(units)))
    ids = ds.tile_boxes()[0]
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
    map_class = despeckle_sparse(units, map_class, int(ds.side))
    counts = ds.class_counts(units, map_class, tiles, k)
    domain.save(project.it_dir(), units, map_class, unc, tiles, probs, counts)
    extra = {"domain_tiles": len(tiles), "domain_units": len(units)}
    return map_class, unc, extra
