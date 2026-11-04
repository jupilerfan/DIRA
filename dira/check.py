# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check`: does dira/pipeline.py satisfy the contract, and how fast are its reads, its encoder and
its trainer? Runs after every edit of pipeline.py and before a trial run."""

from __future__ import annotations

import time
import traceback
from dataclasses import replace

import numpy as np

from dira import pipelinefile, read
from dira.config import Config, constants_for
from dira.core import Pipeline
from dira.dataset import Dataset
from dira.samplers import Sites

BUDGET = {"read_s": 0.5, "view_s": 2.0, "encode_s": 900.0, "fit_s": 60.0}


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
    first = next(iter(ds.bands))
    last = [len(ds.times) - 1] if ds.times else None  # a series also reads one date
    one = ds.read(*ll, widths[-1], [first], last)
    if one.ndim != 4 or one.shape[1] != 1 or (last and one.shape[0] != 1):
        raise ValueError(
            f"{ds.name}.read(bands=[{first!r}], times={last}) -> {one.shape}, "
            f"expected ({'1' if last else 'T'}, 1, H, W)"
        )


CHECK_UNITS = 32  # the box a tiled check encodes: the contract, not the whole area


def _box(ds) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """(row0, col0, rows, cols) of a CHECK_UNITS-wide box at the centre of a random arrived
    tile with imagery, and its units in id order."""
    tiles = ds.random_tiles(1, np.random.default_rng(0))
    if not tiles:
        raise ValueError("no arrived tile holds a valid unit")
    r0, c0, r1, c1 = ds.tile_box(tiles[0])
    h, w = min(CHECK_UNITS, r1 - r0), min(CHECK_UNITS, c1 - c0)
    r0, c0 = (r0 + r1 - h) // 2, (c0 + c1 - w) // 2
    rows, cols = np.arange(r0, r0 + h, dtype=np.int64), np.arange(c0, c0 + w, dtype=np.int64)
    return (r0, c0, h, w), (rows[:, None] * int(ds.side) + cols[None, :]).ravel()


def _pool(pipeline: Pipeline) -> np.ndarray:
    """The units the check exercises: every valid one, or on a tiled grid the valid ones of a
    box in an arrived tile."""
    ds = pipeline.dataset
    if not ds.tiled:
        return ds.valid_units
    units = _box(ds)[1]
    return units[ds.valid_at(units)]


def _view(ds: Dataset, u: int) -> tuple[tuple[float, float], float]:
    """A wide view a labeler could ask for, as a WGS84 point and a width: the whole grid, or on
    a tiled grid twice the checked box around `u`."""
    if ds.tiled:
        return ds.center(u), 2 * CHECK_UNITS * float(ds.unit_m)
    from dira.spatial import square_of

    lon, lat, width_m = square_of(ds, "")
    return (lon, lat), width_m


def _dataset(pipeline: Pipeline, out: dict, units: np.ndarray | None = None) -> int:
    ds = pipeline.dataset
    if not isinstance(ds, Dataset):
        raise TypeError(f"datasets[0] is {type(ds).__name__}, not a dira.Dataset")
    if ds.crs is None or ds.unit_transform is None:
        raise ValueError("datasets[0] must be georeferenced: set crs and bounds")
    side, n = int(ds.side), int(ds.n_units)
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
    view, view_m = _view(ds, u)
    reg = ds.read(*view, view_m, None, [0], 64)
    if reg.shape != (1, b, 64, 64):
        raise ValueError(
            f"read(width_m={view_m:g}, px=64) -> {reg.shape}, expected (1, {b}, 64, 64)"
        )
    tools = read.tools(pipeline.datasets, u)
    img = tools["read"](lon=ll[0], lat=ll[1], buffer=4 * ds.unit_m)
    if not (isinstance(img, list) and len(img) == 2 and isinstance(img[0], str)):
        raise ValueError("read(buffer=...) did not return [caption, image]")
    valid = ds.valid
    out["dataset"] = {
        "side": side,
        "unit_m": float(ds.unit_m),
        "n_units": n,
        "n_tiles": ds.n_tiles,
        "bands": list(ds.bands),
        "times": len(ds.times) if ds.times else 0,
        "crs": str(getattr(ds, "crs", "")),
    }
    if ds.tiled:
        out["dataset"] |= {"tiled": True, "checked_units": int(len(units))}
    else:
        out["dataset"]["valid_share"] = 1.0 if valid is None else round(float(valid.mean()), 3)
    out["timings"]["read_s"] = round(_median(lambda: ds.read(*ll, 7 * ds.unit_m, None)), 4)
    out["timings"]["view_s"] = round(_median(lambda: ds.read(*view, view_m, None, [0], 448)), 4)
    return u


def _encoder(pipeline: Pipeline, out: dict, pool: np.ndarray):
    encoder = pipeline.encoder
    if encoder is None:
        raise ValueError("the pipeline has no encoder: its run only labels")
    t0 = time.perf_counter()
    if pipeline.dataset.tiled:
        from dira.domain import UnitMap

        box, units = _box(pipeline.dataset)
        if not hasattr(encoder, "version"):
            raise TypeError("a tiled dataset's encoder needs version(row0, col0, rows, cols)")
        encoder.version(*box)  # ty: ignore[call-non-callable]  # the feature cache key
        F = encoder.encode_box(*box)  # ty: ignore[unresolved-attribute]
        X = UnitMap(units, np.asarray(F, dtype=np.float32), np.nan)
        sample = np.asarray(X[pool], dtype=np.float32)
        out["timings"]["encode_s"] = round(time.perf_counter() - t0, 3)
        _features(sample, out, [len(pool), sample.shape[1]], False)
        return X
    X = encoder.encode_all()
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
        "nan_values": round(float(missing.mean()), 3),
        "memmap": memmap,
    }


def _trainer(pipeline: Pipeline, X, out: dict, n_fake: int, rows: np.ndarray) -> None:
    from dira.train import fit_model

    trainer = pipeline.trainer
    if trainer is None:
        raise ValueError("the pipeline has no trainer: its run only labels")

    rng = np.random.default_rng(0)
    units = rng.choice(rows, size=min(n_fake, len(rows)), replace=False)
    k = len(pipeline.classes)
    y = rng.integers(0, k, size=len(units))
    y[:k] = np.arange(k)
    w = np.ones(len(units), dtype=np.float32)
    Xs = np.asarray(X[units], dtype=np.float32)
    t0 = time.perf_counter()
    P = fit_model(trainer, Xs, y, k, w).predict_proba(Xs)
    out["timings"]["fit_s"] = round(time.perf_counter() - t0, 3)
    if P.shape != (len(units), k) or not np.allclose(P.sum(1), 1.0, atol=1e-3):
        raise ValueError(f"predict_proba -> {P.shape}, rows must sum to 1 over {k} classes")
    out["trainer"] = {"proba_shape": list(P.shape)}


def _sampler(pipeline: Pipeline, X, out: dict, pool: np.ndarray) -> None:
    import pandas as pd

    from dira.domain import UnitMap
    from dira.project import LABEL_COLUMNS
    from dira.samplers import SampleContext, fill, name_of, picks_of

    ds = pipeline.dataset
    rng = np.random.default_rng(0)
    k = len(pipeline.classes)
    if ds.tiled:
        cand = np.asarray(pool, dtype=np.int64)
        probs = UnitMap(cand, rng.dirichlet(np.ones(k), size=len(cand)), np.nan)
    else:  # every unit with imagery: a sampler may pick anywhere, e.g. a fixed list of sites
        cand = np.asarray(ds.valid_units, dtype=np.int64)
        probs = rng.dirichlet(np.ones(k), size=pipeline.n_units).astype(np.float32)
    ctx = SampleContext(  # no project: a sampler that needs the run (an agent, its files) sits out
        predicted_probs=probs if pipeline.makes_map else None,  # no map: `first` only
        features=X,
        rng=rng,
        labels=pd.DataFrame(columns=LABEL_COLUMNS),
    )
    n = min(10, len(cand))
    t0 = time.perf_counter()
    returned: dict[str, int] = {}
    picked = len(fill(pipeline.samplers, ctx, cand, n, returned=returned))
    for s in pipeline.samplers:  # one the full batch left unasked is asked alone, once
        if name_of(s) not in returned:
            returned[name_of(s)] = len(picks_of(s, ctx, n))
    out["timings"]["sampler_s"] = round(time.perf_counter() - t0, 3)
    # without a map `first` needs the run, and `Sites` picks only in a run: both stay untested
    if n and not picked and pipeline.makes_map and "sites" not in out:
        raise ValueError("no sampler picked a unit")
    names = [name_of(s) for s in pipeline.samplers]
    out["sampler"] = {"names": names, "picked": picked, "asked": n}
    before = replace(ctx, predicted_probs=None, features=None)  # the first batch, before a map
    out["sampler"]["first"] = len(fill(pipeline.samplers, before, cand, n))
    # a sampler that needs the run (an agent, its files) picks nothing here; `_sites` checks Sites
    out["untested"] += [
        name
        for name, s in zip(names, pipeline.samplers)
        if not returned[name] and not isinstance(s, Sites)
    ]


def _sites(sites: Sites, pipeline: Pipeline, out: dict, k: dict) -> None:
    units = sites.units(pipeline.dataset)
    n = len(sites.points)
    out["sites"] = {"given": n, "units": len(units)}
    if not units:
        raise ValueError("no site falls on a unit with imagery")
    if len(units) < n:
        out["warnings"].append(f"{n - len(units)} sites are off the imagery or share a unit")
    batch, iters, n_max = int(k["batch_size"]), int(k["max_iters"]), int(k["n_max"])
    if len(units) > min(batch * iters, n_max):
        out["warnings"].append(
            f"{len(units)} sites, but the run labels at most {batch} a round for {iters} rounds "
            f"and {n_max} in all: raise labelers or max_iters to label them all"
        )
    ds = pipeline.dataset
    if ds.tiled and pipeline.makes_map:
        ids, _, at = ds.tile_lookup(units)
        full = set(ds.full_tiles())
        clipped = sum(ids[j] not in full for j in at if j >= 0)
        if clipped or k["max_tiles"]:
            out["warnings"].append(
                "a tiled run that maps labels a site only once the iteration's tiles include it: "
                f"max_tiles {k['max_tiles'] or 'off'}, {clipped} sites on tiles the area clips, "
                "which the first iteration leaves out"
            )


def check(cfg: Config, n_fake: int = 40) -> dict:
    """Test the parts of pipeline.py in order and stop at the first that fails."""
    out: dict = {
        "ok": False,
        "failed": None,
        "untested": ["labelers"],
        "errors": [],
        "warnings": [],
        "timings": {},
    }
    step = "pipeline"
    try:
        pipeline = pipelinefile.load_pipeline(cfg)
        if len(pipeline.classes) < 2:
            raise ValueError("a map needs at least two classes")
        if pipeline.colors and len(pipeline.colors) < len(pipeline.classes):
            out["warnings"].append("fewer colors than classes: the default palette fills in")
        out["pipeline"] = {
            "name": pipeline.name,
            "classes": pipeline.classes,
            "encoder": type(pipeline.encoder).__name__ if pipeline.makes_map else None,
            "trainer": type(pipeline.trainer).__name__ if pipeline.makes_map else None,
            "annotator": type(pipeline.annotator).__name__,
            "path": str(cfg.pipeline_path),
        }
        step = "dataset"
        pool = _pool(pipeline)
        _dataset(pipeline, out, pool)
        X = None
        if pipeline.makes_map:
            step = "encoder"
            X = _encoder(pipeline, out, pool)
            step = "trainer"
            _trainer(pipeline, X, out, n_fake, pool)
        sites = [s for s in pipeline.samplers if isinstance(s, Sites)]
        if sites:
            step = "sites"
            k = constants_for(cfg)
            for s in sites:
                _sites(s, pipeline, out, k)
        step = "samplers"
        _sampler(pipeline, X, out, pool)
    except Exception as exc:  # the report is the point; every failure is named
        tb = traceback.format_exc(limit=-3)
        out["errors"].append(f"{step}: {type(exc).__name__}: {exc}\n{tb}")
        out["failed"] = step
    for key, limit in BUDGET.items():
        v = out["timings"].get(key)
        if v is not None and v > limit:
            out["warnings"].append(f"{key} {v:.2f} s is over the {limit:g} s budget")
    out["ok"] = not out["errors"]
    return out
