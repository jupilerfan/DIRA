# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check`: does dira/pipeline.py satisfy the contract, and how fast are its reads, its encoder and
its trainer? Runs after every edit of pipeline.py and before a trial run."""

from __future__ import annotations

import time
import traceback

import numpy as np

from dira import pipelinefile, read
from dira.config import Config, settings_for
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
    steps = len(ds.time_labels) if ds.time_labels else 1
    for w in widths:
        arr = ds.read(*ll, w, None)
        if arr.ndim != 4 or arr.shape[1] != b or arr.dtype != np.float32:
            raise ValueError(
                f"{ds.name}.read({ll[0]:.5f}, {ll[1]:.5f}, {w}) -> {arr.shape} {arr.dtype}, "
                f"expected (T, {b}, H, W) float32"
            )
        if arr.shape[0] != steps:
            raise ValueError(
                f"{ds.name}.read returns {arr.shape[0]} time steps, but its time_labels list "
                f"{steps if ds.time_labels else 'none (a static dataset reads 1)'}"
            )
        if arr.shape[2] != arr.shape[3] or arr.shape[2] == 0:
            raise ValueError(f"{ds.name}.read at {ll}, {w} m is not a square: {arr.shape}")
    first = next(iter(ds.bands))
    last = [len(ds.time_labels) - 1] if ds.time_labels else None  # a series also reads one date
    one = ds.read(*ll, widths[-1], [first], last)
    if one.ndim != 4 or one.shape[1] != 1 or (last and one.shape[0] != 1):
        raise ValueError(
            f"{ds.name}.read(bands=[{first!r}], time_indices={last}) -> {one.shape}, "
            f"expected ({'1' if last else 'T'}, 1, H, W)"
        )


def _place(ds: Dataset, unit_m: float) -> tuple[float, float]:
    """A WGS84 place with imagery: the centre of the region, else a random place in it."""
    from dira.dataset import has_data
    from dira.quadtree import lonlat_of
    from dira.samplers import random_places

    if ds.bounds is None or ds.crs is None:
        raise ValueError("datasets[0] must declare its region: set crs and bounds")
    centre = lonlat_of(ds, 0.5, 0.5)
    if has_data(ds, *centre, unit_m):
        return centre
    ctx = _ctx(ds, unit_m)
    got = random_places(ctx, 1) if ctx is not None else []
    if not got:
        raise ValueError("no imagery at the region's centre or at random places in it")
    return got[0]


def _ctx(ds: Dataset, unit_m: float, **kw):
    import pandas as pd

    from dira.run import LABEL_COLUMNS
    from dira.samplers import SampleContext

    fields = dict(places=None, predicted_probs=None, features=None)
    labels = pd.DataFrame(columns=[*LABEL_COLUMNS, "row"])
    rng = np.random.default_rng(0)
    return SampleContext(dataset=ds, unit_m=unit_m, rng=rng, labels=labels, **fields | kw)


def _dataset(pipeline: Pipeline, out: dict) -> tuple[float, float]:
    from dira.spatial import square_of

    ds, u = pipeline.dataset, pipeline.unit_m
    if not isinstance(ds, Dataset):
        raise TypeError(f"datasets[0] is {type(ds).__name__}, not a dira.Dataset")
    ll = _place(ds, u)
    b = len(ds.bands)
    _declared(ds, ll, (u, 7 * u, 40 * u))
    for d in pipeline.datasets[1:]:
        _declared(d, ll, (7 * u,))
    lon, lat, view_m = square_of(ds, "")  # the widest view a labeler can ask for
    reg = ds.read(lon, lat, view_m, None, [0], 64)
    if reg.shape != (1, b, 64, 64):
        raise ValueError(
            f"read(width_m={view_m:g}, px=64) -> {reg.shape}, expected (1, {b}, 64, 64)"
        )
    tools = read.tools(pipeline.datasets, u, ll)
    img = tools["read"](lon=ll[0], lat=ll[1], buffer=4 * u)
    if not (isinstance(img, list) and len(img) == 2 and isinstance(img[0], str)):
        raise ValueError("read(buffer=...) did not return [caption, image]")
    out["dataset"] = {
        "bands": list(ds.bands),
        "n_time_labels": len(ds.time_labels) if ds.time_labels else 0,
        "crs": str(getattr(ds, "crs", "")),
        "bounds": [float(v) for v in ds.bounds or ()],
        "region_m": round(view_m, 1),
        "place": [round(ll[0], 6), round(ll[1], 6)],
    }
    out["timings"]["read_s"] = round(_median(lambda: ds.read(*ll, 7 * u, None)), 4)
    out["timings"]["view_s"] = round(_median(lambda: ds.read(lon, lat, view_m, None, [0], 448)), 4)
    return ll


def _encoder(pipeline: Pipeline, out: dict, ll: tuple[float, float]):
    """One window's features, the window that holds the checked place: (its pixels, its
    features, the layout)."""
    from dira.layout import Layout

    encoder = pipeline.encoder
    if encoder is None:
        raise ValueError("the pipeline has no encoder: its run only labels")
    lay = getattr(encoder, "layout", None)
    if not isinstance(lay, Layout):
        raise TypeError(f"{type(encoder).__name__}.layout is {type(lay).__name__}, not a Layout")
    flat = int(lay.pixels([ll[0]], [ll[1]])[0])
    if flat < 0:
        raise ValueError(f"the place {ll} with imagery is off the encoder's layout")
    w = lay.window_of(flat)
    t0 = time.perf_counter()
    F = np.asarray(encoder.encode(*w))
    out["timings"]["encode_s"] = round(time.perf_counter() - t0, 3)
    if F.ndim != 2 or F.shape[0] != w[2] * w[3] or F.shape[1] < 1:
        raise ValueError(f"encode{w} -> shape {F.shape}, expected ({w[2] * w[3]}, d)")
    if not np.issubdtype(F.dtype, np.floating):
        raise ValueError(f"encode() dtype {F.dtype} is not float")
    F = F.astype(np.float32)
    windows = encoder.windows(0, np.random.default_rng(0))
    allowed = set(lay.windows())
    if any(tuple(int(v) for v in x) not in allowed for x in windows):
        raise ValueError("windows() must return windows of layout.windows()")
    ok = ~np.isnan(F).all(1)
    rows, cols = np.divmod(np.flatnonzero(ok), w[3])
    pixels = (w[0] + rows) * lay.width + w[1] + cols
    _features(F[:: max(1, len(F) // 2000)], out, [int(s) for s in F.shape], False)
    out["encoder"] |= {
        "layout": [lay.height, lay.width],
        "windows": len(lay.windows()),
        "windows_per_iteration": len(windows),
    }
    return pixels, F[ok], lay


def _features(sample: np.ndarray, out: dict, shape: list[int], memmap: bool) -> None:
    if sample.ndim != 2 or sample.shape[1] < 1:
        raise ValueError(f"features of shape {sample.shape}, expected (n, d)")
    missing = np.isnan(sample)
    nan_share = float(missing.all(axis=1).mean())  # pixels without any feature
    if nan_share > 0.5:
        out["warnings"].append(f"{nan_share:.0%} of the checked window has no features (all NaN)")
    out["encoder"] = {
        "shape": shape,
        "nan_share": round(nan_share, 3),
        "nan_values": round(float(missing.mean()), 3),
        "memmap": memmap,
    }


def _trainer(pipeline: Pipeline, X: np.ndarray, out: dict, n_fake: int) -> None:
    from dira.train import fit_model

    trainer = pipeline.trainer
    if trainer is None:
        raise ValueError("the pipeline has no trainer: its run only labels")
    if not len(X):
        raise ValueError("the checked window holds no pixel with features")
    rng = np.random.default_rng(0)
    rows = rng.choice(len(X), size=min(n_fake, len(X)), replace=False)
    k = len(pipeline.classes)
    y = rng.integers(0, k, size=len(rows))
    y[:k] = np.arange(min(k, len(rows)))
    w = np.ones(len(rows), dtype=np.float32)
    Xs = np.asarray(X[rows], dtype=np.float32)
    t0 = time.perf_counter()
    P = fit_model(trainer, Xs, y, k, w).predict_proba(Xs)
    out["timings"]["fit_s"] = round(time.perf_counter() - t0, 3)
    if P.shape != (len(rows), k) or not np.allclose(P.sum(1), 1.0, atol=1e-3):
        raise ValueError(f"predict_proba -> {P.shape}, rows must sum to 1 over {k} classes")
    out["trainer"] = {"proba_shape": list(P.shape)}


def _sampler(pipeline: Pipeline, out: dict, mapped: tuple | None) -> None:
    from dira.samplers import fill, name_of, picks_of

    ds = pipeline.dataset
    rng = np.random.default_rng(0)
    k = len(pipeline.classes)
    if mapped is not None:  # one window as the map, with random probabilities
        pixels, X, lay = mapped
        probs = rng.dirichlet(np.ones(k), size=len(pixels)).astype(np.float32)
        ctx = _ctx(
            ds, pipeline.unit_m, places=lay.places(pixels), predicted_probs=probs, features=X
        )
    else:
        ctx = _ctx(ds, pipeline.unit_m)
    n = 10
    t0 = time.perf_counter()
    returned: dict[str, int] = {}
    picked = len(fill(pipeline.samplers, ctx, n, returned=returned))
    for s in pipeline.samplers:  # one the full batch left unasked is asked alone, once
        if name_of(s) not in returned:
            returned[name_of(s)] = len(picks_of(s, ctx, n))
    out["timings"]["sampler_s"] = round(time.perf_counter() - t0, 3)
    if not picked and "sites" not in out:
        raise ValueError("no sampler picked a place with imagery")
    names = [name_of(s) for s in pipeline.samplers]
    out["sampler"] = {"names": names, "picked": picked, "asked": n}
    if mapped is not None:  # the first batch, before a map
        out["sampler"]["first"] = len(fill(pipeline.samplers, _ctx(ds, pipeline.unit_m), n))
    # a sampler that needs the run (an agent, its files) picks nothing here
    out["untested"] += [
        name
        for name, s in zip(names, pipeline.samplers)
        if not returned[name] and not isinstance(s, Sites)
    ]


def _sites(sites: Sites, pipeline: Pipeline, out: dict, settings: dict) -> None:
    places = sites.places(pipeline.dataset, pipeline.unit_m)
    n = len(sites.points)
    out["sites"] = {"given": n, "places": len(places)}
    if not places:
        raise ValueError("no site lies inside the region with imagery")
    if len(places) < n:
        out["warnings"].append(
            f"{n - len(places)} sites are outside the region, without imagery, or repeated"
        )
    batch, iters, n_max = (
        int(settings["batch_size"]),
        int(settings["max_iters"]),
        int(settings["n_max"]),
    )
    if len(places) > min(batch * iters, n_max):
        out["warnings"].append(
            f"{len(places)} sites, but the run labels at most {batch} a round for {iters} rounds "
            f"and {n_max} in all: raise labelers or max_iters to label them all"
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
            "unit_m": pipeline.unit_m,
            "path": str(cfg.pipeline_path),
        }
        step = "dataset"
        ll = _dataset(pipeline, out)
        mapped = None
        if pipeline.makes_map:
            step = "encoder"
            mapped = _encoder(pipeline, out, ll)
            step = "trainer"
            _trainer(pipeline, mapped[1], out, n_fake)
        sites = [s for s in pipeline.samplers if isinstance(s, Sites)]
        if sites:
            step = "sites"
            settings = settings_for(cfg, pipeline.unit_m)
            for s in sites:
                _sites(s, pipeline, out, settings)
        step = "samplers"
        _sampler(pipeline, out, mapped)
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
