# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import time
import traceback
from typing import cast

import numpy as np

from dira import domain
from dira.config import Config
from dira.core import Encoder, Pipeline, Trainer
from dira.dataset import Dataset, box_at
from dira.layout import Box
from dira.run import load_pipeline

BUDGET = {"read_s": 0.5, "view_s": 2.0, "encode_s": 900.0, "fit_s": 60.0}
FAKE_LABELS = 40


def _median(fn, n: int = 3) -> float:
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _read(ds: Dataset, *args, **kw) -> tuple[np.ndarray, list[str]]:
    got = ds.read(*args, **kw)
    if not isinstance(got, tuple) or len(got) != 2:
        raise ValueError(
            f"{ds.name}.read must return (data, date labels), not {type(got).__name__}"
        )
    arr, labels = np.asarray(got[0]), [str(x) for x in got[1]]
    if arr.ndim != 4 or arr.shape[0] != len(labels):
        raise ValueError(
            f"{ds.name}.read -> {arr.shape} with {len(labels)} date labels: give (T, B, H, W) "
            "and one label per step"
        )
    return arr, labels


def _declared(ds: Dataset, ll: tuple[float, float], widths: tuple[float, ...], crs) -> None:
    if not isinstance(ds, Dataset):
        raise TypeError(f"{type(ds).__name__} is not a dira.Dataset")
    color = tuple(ds.color or ())
    if color and (len(color) not in (1, 3) or not set(color) <= set(ds.bands)):
        raise ValueError(f"{ds.name}: color {color} must name one or three of {list(ds.bands)}")
    b = len(ds.bands)
    dates = list(ds.dates())
    steps = len(dates) or 1
    for w in widths:
        arr, labels = _read(ds, box_at(crs, *ll, w))
        if arr.shape[1] != b or arr.dtype != np.float32:
            raise ValueError(
                f"{ds.name}.read(box at {ll}, {w} m) -> {arr.shape} {arr.dtype}, "
                f"expected (T, {b}, H, W) float32"
            )
        if arr.shape[0] != steps or (dates and labels != dates):
            raise ValueError(
                f"{ds.name}.read returns {arr.shape[0]} steps ({labels}), but dates() lists "
                f"{dates or 'none (a static dataset reads 1)'}"
            )
        if not all(arr.shape[2:]):
            raise ValueError(
                f"{ds.name}.read at {ll}, {w} m has an empty spatial axis: {arr.shape}"
            )
    first = next(iter(ds.bands))
    last = [dates[-1]] if dates else None
    one, labels = _read(ds, box_at(crs, *ll, widths[-1]), [first], last)
    if one.shape[1] != 1 or (last and (one.shape[0] != 1 or labels != last)):
        raise ValueError(
            f"{ds.name}.read(bands=[{first!r}], dates={last}) -> {one.shape} {labels}, "
            f"expected ({'1' if last else 'T'}, 1, H, W)"
        )
    square = box_at(crs, *ll, widths[-1])
    west, south, east, north = square.bounds
    rectangle = Box(crs, (west, south, (west + east) / 2, north))
    one_date = dates[:1] or None
    grid, _ = _read(ds, rectangle, [first], one_date, width=31, height=17)
    if grid.shape != (1, 1, 17, 31) or grid.dtype != np.float32:
        raise ValueError(
            f"{ds.name}.read(width=31, height=17) -> {grid.shape} {grid.dtype}, "
            "expected (1, 1, 17, 31) float32"
        )
    for dims in ({"width": 31}, {"height": 17}):
        try:
            ds.read(rectangle, [first], one_date, **dims)
        except (TypeError, ValueError):
            continue
        except Exception as exc:
            raise ValueError(
                f"{ds.name}.read must reject a single output dimension with TypeError or "
                f"ValueError, not {type(exc).__name__}: {exc}"
            ) from exc
        raise ValueError(f"{ds.name}.read must reject a single output dimension")


def _place(pipeline: Pipeline) -> tuple[float, float]:
    from rasterio.warp import transform

    from dira.dataset import has_data
    from dira.samplers import random_places

    ds, unit_m, region = pipeline.dataset, pipeline.unit_m, pipeline.region
    west, south, east, north = region.bounds
    (lon,), (lat,) = transform(region.crs, "EPSG:4326", [(west + east) / 2], [(south + north) / 2])
    center = (lon, lat)
    if has_data(ds, *center, unit_m, region.crs):
        return center
    ctx = _ctx(pipeline)
    for sampler in pipeline.samplers:
        for p in sampler.pick(ctx, 1):
            if has_data(ds, p.lon, p.lat, unit_m, region.crs):
                return p.lon, p.lat
    got = random_places(ctx, 1)
    if not got:
        raise ValueError(
            "no imagery at the region's center, at the samplers' picks or at random places in it"
        )
    return got[0]


def _ctx(pipeline: Pipeline, **kw):
    from dira import labels as lab
    from dira.samplers import SampleContext

    fields = dict(places=None, predicted_probs=None, features=None)
    labels = lab.empty().assign(code=[], lon=[], lat=[], row=[])
    return SampleContext(
        dataset=pipeline.dataset,
        region=pipeline.region,
        unit_m=pipeline.unit_m,
        rng=np.random.default_rng(0),
        labels=labels,
        **fields | kw,
    )


def _dataset(pipeline: Pipeline, out: dict) -> tuple[float, float]:

    from dira import read
    from dira.job import Job
    from dira.samplers import Pick

    ds, u = pipeline.dataset, pipeline.unit_m
    ll = _place(pipeline)
    b = len(ds.bands)
    crs = pipeline.region.crs
    _declared(ds, ll, (u, 7 * u, 40 * u), crs)
    for d in pipeline.datasets[1:]:
        _declared(d, ll, (7 * u,), crs)
    west, south, east, north = pipeline.region.bounds
    view_m = max(east - west, north - south)
    cx, cy, half = (west + east) / 2, (south + north) / 2, view_m / 2
    view_box = Box(crs, (cx - half, cy - half, cx + half, cy + half))
    first = ds.dates()[:1] or None
    reg, _ = _read(ds, view_box, None, first, width=64, height=64)
    if reg.shape != (1, b, 64, 64):
        raise ValueError(f"read(width=64, height=64) -> {reg.shape}, expected (1, {b}, 64, 64)")
    read.image(Job(pipeline, Pick(ll[0], ll[1], 4 * u)), ds, None, None, None, None)
    out["dataset"] = {
        "bands": list(ds.bands),
        "n_dates": len(ds.dates()),
        "region_m": round(view_m, 1),
        "place": [round(ll[0], 6), round(ll[1], 6)],
    }
    out["timings"]["read_s"] = round(_median(lambda: ds.read(box_at(crs, *ll, 7 * u))), 4)
    out["timings"]["view_s"] = round(
        _median(lambda: ds.read(view_box, None, first, width=448, height=448)), 4
    )
    return ll


def _encoder(pipeline: Pipeline, out: dict, ll: tuple[float, float]):
    from dira.layout import Layout

    encoder = cast(Encoder, pipeline.encoder)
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
    pixels, X = domain.valid(F, w, lay.width)
    missing = np.isnan(F[:: max(1, len(F) // 2000)])
    nan_share = float(missing.all(axis=1).mean())
    if nan_share > 0.5:
        out["warnings"].append(f"{nan_share:.0%} of the checked window has no features (all NaN)")
    out["encoder"] = {
        "shape": [int(s) for s in F.shape],
        "nan_share": round(nan_share, 3),
        "nan_values": round(float(missing.mean()), 3),
        "layout": [lay.height, lay.width],
        "windows": len(lay.windows()),
        "windows_per_iteration": len(windows),
    }
    return pixels, X, lay


def _trainer(pipeline: Pipeline, mapped: tuple, out: dict) -> None:
    import pandas as pd
    from shapely.geometry import Point

    pixels, X, lay = mapped
    if not len(X):
        raise ValueError("the checked window holds no pixel with features")
    rng = np.random.default_rng(0)
    rows = rng.choice(len(X), size=min(FAKE_LABELS, len(X)), replace=False)
    k = len(pipeline.classes)
    y = rng.integers(0, k, size=len(rows))
    y[:k] = np.arange(min(k, len(rows)))
    places = lay.places(pixels[rows])
    labels = pd.DataFrame(
        {
            "id": [f"check/d{i}" for i in range(len(rows))],
            "geometry": [Point(lon, lat) for lon, lat in places],
            "label": [pipeline.classes[c] for c in y],
            "code": y,
            "note": None,
            "attributes": "{}",
            "job": "check",
            "iteration": 0,
        }
    )
    Xs = np.asarray(X[rows], dtype=np.float32)
    t0 = time.perf_counter()
    P = np.asarray(
        cast(Trainer, pipeline.trainer)
        .fit(labels, cast(Encoder, pipeline.encoder))
        .predict_proba(Xs)
    )
    out["timings"]["fit_s"] = round(time.perf_counter() - t0, 3)
    if P.shape != (len(rows), k) or not np.allclose(P.sum(1), 1.0, atol=1e-3):
        raise ValueError(f"predict_proba -> {P.shape}, rows must sum to 1 over {k} classes")
    out["trainer"] = {"proba_shape": list(P.shape)}


def _sampler(pipeline: Pipeline, out: dict, mapped: tuple | None) -> None:
    from dira.samplers import fill

    rng = np.random.default_rng(0)
    k = len(pipeline.classes)
    ctx = _ctx(pipeline)
    if mapped is not None:
        pixels, X, lay = mapped
        keep = lay.in_region(pipeline.region, pixels)
        pixels, X = pixels[keep], X[keep]
        if len(pixels):
            probs = rng.dirichlet(np.ones(k), size=len(pixels)).astype(np.float32)
            ctx = _ctx(pipeline, places=lay.places(pixels), predicted_probs=probs, features=X)
    n = 10
    t0 = time.perf_counter()
    returned: dict[str, int] = {}
    picked = len(fill(pipeline.samplers, ctx, n, returned))
    names = [f"{i}:{type(s).__name__}" for i, s in enumerate(pipeline.samplers)]
    for name, s in zip(names, pipeline.samplers):
        if name not in returned:
            returned[name] = len(s.pick(ctx, n))
    out["timings"]["sampler_s"] = round(time.perf_counter() - t0, 3)
    if not picked:
        raise ValueError("no sampler picked a place with imagery")
    out["sampler"] = {"names": names, "picked": picked, "asked": n}
    if mapped is not None:
        out["sampler"]["first"] = len(fill(pipeline.samplers, _ctx(pipeline), n))
    out["untested"] += [name for name in names if not returned[name]]


def check(cfg: Config) -> dict:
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
        pipeline = load_pipeline(cfg)
        if pipeline.colors and len(pipeline.colors) < len(pipeline.classes):
            out["warnings"].append("fewer colors than classes: the default palette fills in")
        out["pipeline"] = {
            "name": pipeline.name,
            "classes": pipeline.classes,
            "encoder": type(pipeline.encoder).__name__ if pipeline.makes_map else None,
            "trainer": type(pipeline.trainer).__name__ if pipeline.makes_map else None,
            "unit_m": pipeline.unit_m,
            "region": pipeline.region.as_dict(),
            "path": str(cfg.pipeline_path),
        }
        step = "dataset"
        ll = _dataset(pipeline, out)
        mapped = None
        if pipeline.makes_map:
            step = "encoder"
            mapped = _encoder(pipeline, out, ll)
            step = "trainer"
            _trainer(pipeline, mapped, out)
        step = "samplers"
        _sampler(pipeline, out, mapped)
    except Exception as exc:
        tb = traceback.format_exc(limit=-3)
        out["errors"].append(f"{step}: {type(exc).__name__}: {exc}\n{tb}")
        out["failed"] = step
    for key, limit in BUDGET.items():
        v = out["timings"].get(key)
        if v is not None and v > limit:
            out["warnings"].append(f"{key} {v:.2f} s is over the {limit:g} s budget")
    out["ok"] = not out["errors"]
    return out
