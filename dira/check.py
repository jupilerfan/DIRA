# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check`: does dira/case.py satisfy the contract, and how fast are its reads, its encoder and
its trainer? Runs before a paid run and after every edit of case.py."""

from __future__ import annotations

import time
import traceback

import numpy as np

from dira import casefile, read
from dira.config import Config
from dira.core import Case
from dira.dataset import Dataset

BUDGET = {"window_s": 0.5, "region_s": 2.0, "encode_s": 900.0, "fit_s": 60.0}


def _median(fn, n: int = 3) -> float:
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _dataset(case: Case, out: dict) -> int:
    ds = case.dataset
    if not isinstance(ds, Dataset):
        raise TypeError(f"datasets[0] is {type(ds).__name__}, not a dira.Dataset")
    side, n = int(ds.side), int(ds.n_units)
    if n != side * side:
        raise ValueError(f"n_units {n} != side^2 {side * side}")
    if ds.unit_xy is not None and len(ds.unit_xy) != n:
        raise ValueError("unit_xy length differs from n_units")
    for c in ds.cells:
        for key in ("id", "row", "col"):
            if key not in c:
                raise ValueError(f"cell {c} lacks {key!r}")
    units = ds.units_in([int(c["id"]) for c in ds.cells])
    if len(units) == 0:
        raise ValueError("no valid unit")
    u = int(units[len(units) // 2])
    b = len(ds.bands)
    for w in (ds.unit_m, 7 * ds.unit_m, 40 * ds.unit_m):
        arr = ds.window(u, w, None)
        if arr.ndim != 4 or arr.shape[1] != b or arr.dtype != np.float32:
            raise ValueError(
                f"window({u}, {w}) -> {arr.shape} {arr.dtype}, expected (T, {b}, H, W) float32"
            )
        if arr.shape[2] != arr.shape[3] or arr.shape[2] == 0:
            raise ValueError(f"window({u}, {w}) is not a square: {arr.shape}")
    reg = ds.region(0.0, 0.0, 1.0, 1.0, 64, [0])
    if reg.shape != (1, b, 64, 64):
        raise ValueError(f"region(0,0,1,1,64) -> {reg.shape}, expected (1, {b}, 64, 64)")
    ll = ds.lonlat(u)
    if ll is None or not all(np.isfinite(ll)):
        raise ValueError(f"lonlat({u}) -> {ll}")
    tools = read.tools(case.datasets, u)
    img = tools["read"](buffer=4 * ds.unit_m)
    if not (isinstance(img, list) and len(img) == 2 and isinstance(img[0], str)):
        raise ValueError("read(buffer=...) did not return [caption, image]")
    valid = ds.valid
    out["dataset"] = {
        "side": side,
        "unit_m": float(ds.unit_m),
        "n_units": n,
        "n_cells": len(ds.cells),
        "valid_share": 1.0 if valid is None else round(float(valid.mean()), 3),
        "bands": list(ds.bands),
        "times": len(ds.times) if ds.times else 0,
        "crs": str(getattr(ds, "crs", "")),
    }
    out["timings"]["window_s"] = round(_median(lambda: ds.window(u, 7 * ds.unit_m, None)), 4)
    out["timings"]["region_s"] = round(_median(lambda: ds.region(0.0, 0.0, 1.0, 1.0, 448, [0])), 4)
    return u


def _encoder(case: Case, out: dict) -> np.ndarray:
    t0 = time.perf_counter()
    X = case.encoder.encode_all()
    out["timings"]["encode_s"] = round(time.perf_counter() - t0, 3)
    n = case.n_units
    if getattr(X, "ndim", 0) != 2 or X.shape[0] != n or X.shape[1] < 1:
        raise ValueError(f"encode_all() -> shape {getattr(X, 'shape', None)}, expected ({n}, d)")
    if not np.issubdtype(X.dtype, np.floating):
        raise ValueError(f"encode_all() dtype {X.dtype} is not float")
    valid = case.dataset.valid
    rows = np.arange(n) if valid is None else np.flatnonzero(valid)
    sample = np.asarray(X[rows[:: max(1, len(rows) // 2000)]], dtype=np.float32)
    missing = np.isnan(sample)
    nan_share = float(missing.all(axis=1).mean())  # units without any feature
    if nan_share > 0.5:
        raise ValueError(f"{nan_share:.0%} of valid units have no features (all NaN)")
    out["encoder"] = {
        "shape": [int(s) for s in X.shape],
        "nan_share": round(nan_share, 3),
        "nan_cells": round(float(missing.mean()), 3),
        "memmap": isinstance(X, np.memmap),
    }
    return X


def _trainer(case: Case, X: np.ndarray, out: dict, n_fake: int) -> None:
    from dira.train import cross_validate, fit_model

    valid = case.dataset.valid
    rows = np.arange(case.n_units) if valid is None else np.flatnonzero(valid)
    rng = np.random.default_rng(0)
    units = rng.choice(rows, size=min(n_fake, len(rows)), replace=False)
    k = len(case.classes)
    y = rng.integers(0, k, size=len(units))
    y[:k] = np.arange(k)
    w = np.ones(len(units), dtype=np.float32)
    Xs = np.asarray(X[units], dtype=np.float32)
    t0 = time.perf_counter()
    P = fit_model(case.trainer, Xs, y, k, w).predict_proba(Xs)
    out["timings"]["fit_s"] = round(time.perf_counter() - t0, 3)
    if P.shape != (len(units), k) or not np.allclose(P.sum(1), 1.0, atol=1e-3):
        raise ValueError(f"predict_proba -> {P.shape}, rows must sum to 1 over {k} classes")
    t0 = time.perf_counter()
    cv, _ = cross_validate(case.trainer, Xs, y, case.unit_cell[units], k, seed=0, w=w)
    out["timings"]["cv_s"] = round(time.perf_counter() - t0, 3)
    out["trainer"] = {
        "proba_shape": list(P.shape),
        "cv": cv.get("f1"),
        "degenerate": cv.get("degenerate"),
    }


def _sampler(case: Case, X: np.ndarray, out: dict, cfg: Config) -> None:
    from dira.config import constants_for
    from dira.samplers import Where, sanitize

    ds = case.dataset
    cand = case.units_in(case.cell_ids[:4])  # a few cells: enough to exercise the contract
    rng = np.random.default_rng(0)
    map_class = np.full(case.n_units, -1, dtype=np.int16)
    map_class[cand] = rng.integers(0, len(case.classes), size=len(cand))
    unc = np.full(case.n_units, np.nan, dtype=np.float32)
    unc[cand] = rng.random(len(cand))
    sep = float(constants_for(cfg, ds.unit_m)["min_sep_m"]) if ds.unit_xy is not None else 0.0
    where = Where(
        map_class=map_class, uncertainty=unc, features=X, unit_xy=ds.unit_xy, min_sep_m=sep, rng=rng
    )
    n = min(10, len(cand))
    t0 = time.perf_counter()
    picks = sanitize(case.sampler.pick(where, cand, n), cand, n)
    out["timings"]["sampler_s"] = round(time.perf_counter() - t0, 3)
    if n and not picks:
        raise ValueError("pick() returned no unit")
    out["sampler"] = {"name": type(case.sampler).__name__, "picked": len(picks), "asked": n}


def check(cfg: Config, n_fake: int = 40) -> dict:
    out: dict = {"ok": False, "errors": [], "warnings": [], "timings": {}}
    step = "case"
    try:
        case = casefile.load_case(cfg)
        if len(case.classes) < 2:
            raise ValueError("a map needs at least two classes")
        if case.colors and len(case.colors) < len(case.classes):
            out["warnings"].append("fewer colors than classes: the default palette fills in")
        out["case"] = {
            "name": case.name,
            "classes": case.classes,
            "encoder": type(case.encoder).__name__,
            "trainer": type(case.trainer).__name__,
            "path": str(cfg.case_path),
        }
        step = "dataset"
        _dataset(case, out)
        step = "encoder"
        X = _encoder(case, out)
        step = "trainer"
        _trainer(case, X, out, n_fake)
        step = "sampler"
        _sampler(case, X, out, cfg)
    except Exception as exc:  # the report is the point; every failure is named
        tb = traceback.format_exc(limit=-3)
        out["errors"].append(f"{step}: {type(exc).__name__}: {exc}\n{tb}")
    for key, limit in BUDGET.items():
        v = out["timings"].get(key)
        if v is not None and v > limit:
            out["warnings"].append(f"{key} {v:.2f} s is over the {limit:g} s budget")
    out["ok"] = not out["errors"]
    return out
