# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check`: does dira/pipeline.py satisfy the contract, and how fast are its reads, its encoder and
its trainer? Runs before a paid run and after every edit of pipeline.py."""

from __future__ import annotations

import time
import traceback

import numpy as np

from dira import pipelinefile, read
from dira.config import Config
from dira.core import Pipeline
from dira.dataset import Dataset

BUDGET = {"read_s": 0.5, "region_s": 2.0, "encode_s": 900.0, "fit_s": 60.0}


def _median(fn, n: int = 3) -> float:
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _declared(ds: Dataset, ll: tuple[float, float], widths: tuple[float, ...]) -> None:
    """What every dataset the `read` tool serves must declare and read at the WGS84 point."""
    if not isinstance(ds, Dataset):
        raise TypeError(f"{type(ds).__name__} is not a dira.Dataset")
    if ds.true_color is not None and not (
        len(ds.true_color) == 3 and set(ds.true_color) <= set(ds.bands)
    ):
        raise ValueError(
            f"{ds.name}: true_color {ds.true_color} must name three of {list(ds.bands)}"
        )
    if ds.stretch is not None and len(ds.stretch) != 2:
        raise ValueError(f"{ds.name}: stretch {ds.stretch} is not (lo, hi)")
    b = len(ds.bands)
    for w in widths:
        arr = ds.read(*ll, w, None)
        if arr.ndim != 4 or arr.shape[1] != b or arr.dtype != np.float32:
            raise ValueError(
                f"{ds.name}.read({ll[0]:.5f}, {ll[1]:.5f}, {w}) -> {arr.shape} {arr.dtype}, "
                f"expected (T, {b}, H, W) float32"
            )
        if arr.shape[2] != arr.shape[3] or arr.shape[2] == 0:
            raise ValueError(f"{ds.name}.read at {ll}, {w} m is not a square: {arr.shape}")


TILED_CELLS = 2  # cells a tiled check encodes: the contract, not the whole area


def _pool(pipeline: Pipeline) -> np.ndarray:
    """The units the check exercises: every valid one, or on a tiled grid those of a couple
    of random cells of arrived tiles."""
    ds = pipeline.dataset
    if not ds.tiled:
        return ds.valid_units
    from dira.tiles import as_tiled

    tds = as_tiled(ds)
    cells = tds.random_cells(TILED_CELLS, np.random.default_rng(0))
    tds.prefetch(cells)
    return tds.units_in(cells)


def _box(ds: Dataset, u: int) -> tuple[float, float, float, float]:
    """The whole grid, or on a tiled grid two cells around `u`, as region fractions."""
    if not ds.tiled:
        return 0.0, 0.0, 1.0, 1.0
    side, half = int(ds.side), int(ds.cell_units)
    row, col = divmod(int(u), side)
    r0, c0 = max(row - half, 0), max(col - half, 0)
    return c0 / side, r0 / side, min(c0 + 2 * half, side) / side, min(r0 + 2 * half, side) / side


def _dataset(pipeline: Pipeline, out: dict, units: np.ndarray | None = None) -> int:
    ds = pipeline.dataset
    if not isinstance(ds, Dataset):
        raise TypeError(f"datasets[0] is {type(ds).__name__}, not a dira.Dataset")
    side, n = int(ds.side), int(ds.n_units)
    if side % int(ds.cells_side):
        raise ValueError(f"side {side} is not a multiple of cells_side {ds.cells_side}")
    if ds.crs is None or ds.unit_transform is None:
        raise ValueError("datasets[0] must be georeferenced: set crs and unit_transform")
    if not ds.tiled and ds.valid is not None and ds.valid.shape != (n,):
        raise ValueError(f"valid has shape {ds.valid.shape}, expected ({n},)")
    units = _pool(pipeline) if units is None else units
    if len(units) == 0:
        raise ValueError("no valid unit")
    u = int(units[len(units) // 2])
    b = len(ds.bands)
    ll = ds.center(u)
    if not all(np.isfinite(ll)):
        raise ValueError(f"center({u}) -> {ll}")
    _declared(ds, ll, (ds.unit_m, 7 * ds.unit_m, 40 * ds.unit_m))
    for d in pipeline.datasets[1:]:
        _declared(d, ll, (7 * d.unit_m,))
    box = _box(ds, u)
    reg = ds.region(*box, 64, [0])
    if reg.shape != (1, b, 64, 64):
        raise ValueError(f"region({box}, 64) -> {reg.shape}, expected (1, {b}, 64, 64)")
    tools = read.tools(pipeline.datasets, u)
    img = tools["read"](buffer=4 * ds.unit_m)
    if not (isinstance(img, list) and len(img) == 2 and isinstance(img[0], str)):
        raise ValueError("read(buffer=...) did not return [caption, image]")
    valid = ds.valid
    out["dataset"] = {
        "side": side,
        "unit_m": float(ds.unit_m),
        "n_units": n,
        "n_cells": ds.n_cells,
        "bands": list(ds.bands),
        "times": len(ds.times) if ds.times else 0,
        "crs": str(getattr(ds, "crs", "")),
    }
    if ds.tiled:
        out["dataset"] |= {"tiled": True, "checked_units": int(len(units))}
    else:
        out["dataset"]["valid_share"] = 1.0 if valid is None else round(float(valid.mean()), 3)
    out["timings"]["read_s"] = round(_median(lambda: ds.read(*ll, 7 * ds.unit_m, None)), 4)
    out["timings"]["region_s"] = round(_median(lambda: ds.region(*box, 448, [0])), 4)
    return u


def _encoder(pipeline: Pipeline, out: dict, pool: np.ndarray, cfg: Config):
    t0 = time.perf_counter()
    if pipeline.dataset.tiled:
        from dira.tiles import FeatureStore

        X = FeatureStore(pipeline.dataset, pipeline.encoder, cfg.cache_dir / "cells")
        sample = np.asarray(X[pool], dtype=np.float32)
        out["timings"]["encode_s"] = round(time.perf_counter() - t0, 3)
        _features(sample, out, [len(pool), sample.shape[1]], False)
        return X
    X = pipeline.encoder.encode_all()
    out["timings"]["encode_s"] = round(time.perf_counter() - t0, 3)
    n = pipeline.n_units
    if getattr(X, "ndim", 0) != 2 or X.shape[0] != n or X.shape[1] < 1:
        raise ValueError(f"encode_all() -> shape {getattr(X, 'shape', None)}, expected ({n}, d)")
    if not np.issubdtype(X.dtype, np.floating):
        raise ValueError(f"encode_all() dtype {X.dtype} is not float")
    valid = pipeline.dataset.valid
    rows = np.arange(n) if valid is None else np.flatnonzero(valid)
    sample = np.asarray(X[rows[:: max(1, len(rows) // 2000)]], dtype=np.float32)
    _features(sample, out, [int(s) for s in X.shape], isinstance(X, np.memmap))
    return X


def _features(sample: np.ndarray, out: dict, shape: list[int], memmap: bool) -> None:
    if sample.ndim != 2 or sample.shape[1] < 1:
        raise ValueError(f"features of shape {sample.shape}, expected (n, d)")
    missing = np.isnan(sample)
    nan_share = float(missing.all(axis=1).mean())  # units without any feature
    if nan_share > 0.5:
        raise ValueError(f"{nan_share:.0%} of valid units have no features (all NaN)")
    out["encoder"] = {
        "shape": shape,
        "nan_share": round(nan_share, 3),
        "nan_cells": round(float(missing.mean()), 3),
        "memmap": memmap,
    }


def _trainer(pipeline: Pipeline, X, out: dict, n_fake: int, rows: np.ndarray) -> None:
    from dira.train import cross_validate, fit_model

    rng = np.random.default_rng(0)
    units = rng.choice(rows, size=min(n_fake, len(rows)), replace=False)
    k = len(pipeline.classes)
    y = rng.integers(0, k, size=len(units))
    y[:k] = np.arange(k)
    w = np.ones(len(units), dtype=np.float32)
    Xs = np.asarray(X[units], dtype=np.float32)
    t0 = time.perf_counter()
    P = fit_model(pipeline.trainer, Xs, y, k, w).predict_proba(Xs)
    out["timings"]["fit_s"] = round(time.perf_counter() - t0, 3)
    if P.shape != (len(units), k) or not np.allclose(P.sum(1), 1.0, atol=1e-3):
        raise ValueError(f"predict_proba -> {P.shape}, rows must sum to 1 over {k} classes")
    t0 = time.perf_counter()
    cv, _ = cross_validate(pipeline.trainer, Xs, y, pipeline.unit_cell[units], k, seed=0, w=w)
    out["timings"]["cv_s"] = round(time.perf_counter() - t0, 3)
    out["trainer"] = {
        "proba_shape": list(P.shape),
        "cv": cv.get("f1"),
        "degenerate": cv.get("degenerate"),
    }


def _sampler(pipeline: Pipeline, X, out: dict, cfg: Config, pool: np.ndarray) -> None:
    from dira.config import constants_for
    from dira.domain import UnitMap
    from dira.samplers import SampleContext, fill

    ds = pipeline.dataset
    rng = np.random.default_rng(0)
    if ds.tiled:
        cand = pool
        map_class = UnitMap(cand, rng.integers(0, len(pipeline.classes), size=len(cand)), -1)
        unc = UnitMap(cand, rng.random(len(cand)).astype(np.float32), np.nan)
    else:
        cand = pipeline.units_in(pipeline.cell_ids[:4])  # a few cells: enough for the contract
        map_class = np.full(pipeline.n_units, -1, dtype=np.int16)
        map_class[cand] = rng.integers(0, len(pipeline.classes), size=len(cand))
        unc = np.full(pipeline.n_units, np.nan, dtype=np.float32)
        unc[cand] = rng.random(len(cand))
    sep = float(constants_for(cfg, ds.unit_m)["min_sep_m"]) if ds.unit_xy is not None else 0.0
    ctx = SampleContext(  # no project: a sampler that needs the run (an agent, its files) sits out
        map_class=map_class, uncertainty=unc, features=X, unit_xy=ds.unit_xy, min_sep_m=sep, rng=rng
    )
    n = min(10, len(cand))
    t0 = time.perf_counter()
    picked = len(fill(pipeline.samplers, ctx, cand, n))
    out["timings"]["sampler_s"] = round(time.perf_counter() - t0, 3)
    if n and not picked:
        raise ValueError("no sampler picked a unit")
    names = [type(s).__name__ for s in pipeline.samplers]
    out["sampler"] = {"names": names, "picked": picked, "asked": n}


def _subclasses(pipeline) -> None:
    names = [s for subs in pipeline.subclasses.values() for s in subs]
    for parent in pipeline.subclasses:
        if parent not in pipeline.classes:
            raise ValueError(f"subclasses of {parent!r}: not a class")
    for s in names:
        if s in pipeline.classes:
            raise ValueError(f"subclass {s!r} is already a class")
    if len(set(names)) < len(names):
        raise ValueError("a subclass is listed twice")


def check(cfg: Config, n_fake: int = 40) -> dict:
    out: dict = {"ok": False, "errors": [], "warnings": [], "timings": {}}
    step = "pipeline"
    try:
        pipeline = pipelinefile.load_pipeline(cfg)
        if len(pipeline.classes) < 2:
            raise ValueError("a map needs at least two classes")
        if pipeline.colors and len(pipeline.colors) < len(pipeline.classes):
            out["warnings"].append("fewer colors than classes: the default palette fills in")
        _subclasses(pipeline)
        out["pipeline"] = {
            "name": pipeline.name,
            "classes": pipeline.classes,
            "subclasses": pipeline.subclasses,
            "encoder": type(pipeline.encoder).__name__,
            "trainer": type(pipeline.trainer).__name__,
            "path": str(cfg.pipeline_path),
        }
        step = "dataset"
        pool = _pool(pipeline)
        _dataset(pipeline, out, pool)
        step = "encoder"
        X = _encoder(pipeline, out, pool, cfg)
        step = "trainer"
        _trainer(pipeline, X, out, n_fake, pool)
        step = "sampler"
        _sampler(pipeline, X, out, cfg, pool)
    except Exception as exc:  # the report is the point; every failure is named
        tb = traceback.format_exc(limit=-3)
        out["errors"].append(f"{step}: {type(exc).__name__}: {exc}\n{tb}")
    for key, limit in BUDGET.items():
        v = out["timings"].get(key)
        if v is not None and v > limit:
            out["warnings"].append(f"{key} {v:.2f} s is over the {limit:g} s budget")
    out["ok"] = not out["errors"]
    return out
