# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from dira import (
    IO_LOCK,
    Box,
    Dataset,
    Encoder,
    Layout,
    Pick,
    Pipeline,
    Sampler,
    Trainer,
)
from dira.dataset import has_data, place, select
from dira.layout import inside, transformer
from dira.samplers import open_rows, random_picks, scores
from tests.fixtures.world import CLASSES, DESCRIPTION

ROOT = Path(__file__).resolve().parents[2]


def layout(descriptions) -> tuple[list[str] | None, list[str]]:
    from dira.dataset import span

    names = [d or f"b{i + 1}" for i, d in enumerate(descriptions)]
    parts = [d.rsplit("_", 1) for d in names]
    heads = list(dict.fromkeys(p[0] for p in parts if len(p) == 2))
    if len(heads) < 2 or len(names) % len(heads) or any(len(p) < 2 for p in parts):
        return None, names
    b = len(names) // len(heads)
    if [p[1] for p in parts] != [p[1] for p in parts[:b]] * len(heads):
        return None, names
    try:
        for h in heads:
            span(h)
    except ValueError:
        return None, names
    return heads, [p[1] for p in parts[:b]]


class World(Dataset):
    name = "image"
    color: tuple[str, ...] = ("r", "g", "b")

    def __init__(self, path, description=""):
        import rasterio

        with IO_LOCK, rasterio.open(path) as src:
            raw = src.read()
            arr = raw.astype(np.float32)
            if src.nodata is not None:
                arr[raw == src.nodata] = np.nan
            self.crs, self.res = src.crs, float(abs(src.res[0]))
            self.transform = src.transform
            west, south, east, north = (float(v) for v in src.bounds)
            self.bounds = (west, south, east, north)
            self.labels, names = layout(src.descriptions)
        self.arr = arr.reshape(len(self.labels or [0]), len(names), *arr.shape[1:])
        self._native_layout = Layout(self.crs, self.transform, *self.arr.shape[2:])
        self.bands = {n: n for n in names}
        self.description = description or DESCRIPTION
        if not {"r", "g", "b"} <= set(names):
            self.color = ()

    def dates(self):
        return list(self.labels or [])

    def read(self, box: Box, bands=None, dates=None, *, width=None, height=None):
        from rasterio.transform import from_bounds
        from rasterio.warp import transform

        if (width is None) != (height is None):
            raise ValueError("give both width and height")
        h, w = self.arr.shape[2:]
        if width is None:
            if box.crs == self.crs:
                row0, col0, height, width = self._native_layout.centered_window(box.bounds)
                rows, cols = np.meshgrid(
                    np.arange(row0, row0 + height), np.arange(col0, col0 + width), indexing="ij"
                )
                keep = np.ones((height, width), bool)
            else:
                lay = self._native_layout
                row0, col0, row1, col1 = lay.span(box)
                height, width = max(1, row1 - row0), max(1, col1 - col0)
                rows, cols = np.meshgrid(
                    np.arange(row0, row0 + height), np.arange(col0, col0 + width), indexing="ij"
                )
                keep = lay.in_region(box, (rows * w + cols).ravel()).reshape(height, width)
        else:
            if height is None or width < 1 or height < 1:
                raise ValueError("width and height must be positive")
            rows, cols = np.indices((height, width))
            xs, ys = from_bounds(*box.bounds, width, height) * (cols + 0.5, rows + 0.5)
            if box.crs != self.crs:
                xs, ys = transform(box.crs, self.crs, xs.ravel(), ys.ravel())
            cs, rs = ~self.transform * (np.asarray(xs), np.asarray(ys))
            cols = np.floor(cs).astype(int).reshape(height, width)
            rows = np.floor(rs).astype(int).reshape(height, width)
            keep = np.ones((height, width), bool)
        steps = select(self.labels or [], dates)
        picks = [list(self.bands).index(b) for b in bands or self.bands]
        keep &= (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        out = self.arr[
            np.asarray(list(steps))[:, None, None, None],
            np.asarray(picks)[None, :, None, None],
            rows.clip(0, h - 1)[None, None],
            cols.clip(0, w - 1)[None, None],
        ]
        out[..., ~keep] = np.nan
        return out, [self.labels[t] for t in steps] if self.labels else [""]


class UnitMeans(Encoder):
    def __init__(self, ds: World, pixel_m=None):
        self.ds = ds
        self.px = max(1, round(float(pixel_m or ds.res) / ds.res))
        self.layout = Layout.over(ds.crs, ds.bounds, self.px * ds.res)
        self.calls: list[tuple[int, int, int, int]] = []

    def encode(self, row0, col0, rows, cols) -> np.ndarray:
        self.calls.append((row0, col0, rows, cols))
        ds = self.ds
        px = self.px
        planes = ds.arr.reshape(-1, *ds.arr.shape[2:])
        b, h, w = planes.shape
        out = np.full((b, rows * px, cols * px), np.nan, np.float32)
        r0, c0 = row0 * px, col0 * px
        r1, c1 = min(r0 + rows * px, h), min(c0 + cols * px, w)
        if r1 > r0 and c1 > c0:
            out[:, : r1 - r0, : c1 - c0] = planes[:, r0:r1, c0:c1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means = np.nanmean(out.reshape(b, rows, px, cols, px), axis=(2, 4))
        return means.reshape(b, rows * cols).T.astype(np.float32)


class Forest(Trainer):
    def __init__(self, k: int, n_estimators: int = 30):
        self.k, self.n_estimators = k, n_estimators

    def fit(self, labels, encoder):
        from dira_examples.trainers import RandomForestTrainer

        params = {"n_estimators": self.n_estimators, "n_jobs": 1, "random_state": 0}
        return RandomForestTrainer(["c"] * self.k, **params).fit(labels, encoder)


ASK_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"part": {"type": "string"}, "hint": {"type": "string"}},
                "required": ["part", "hint"],
            },
        }
    },
    "required": ["tasks"],
}


class Asker(Sampler):
    def pick(self, ctx, n):
        if ctx.predicted_probs is None:
            return []
        answer = ctx.ask(f"Where should {CLASSES} be labeled next?", ASK_SCHEMA) or {}
        return [part_pick(ctx.region, t["part"], t["hint"]) for t in answer.get("tasks", [])][:n]


def frac_box(region: Box, fx0: float, fy0: float, fx1: float, fy1: float) -> Box:
    west, south, east, north = region.bounds
    w, h = east - west, north - south
    return Box(region.crs, (west + fx0 * w, north - fy1 * h, west + fx1 * w, north - fy0 * h))


def lonlat_of(region: Box, fx: float, fy: float) -> tuple[float, float]:
    west, south, east, north = region.bounds
    x, y = west + fx * (east - west), north - fy * (north - south)
    lon, lat = transformer(region.crs, "EPSG:4326").transform(x, y)
    return float(lon), float(lat)


def area(region: Box, fx0: float, fy0: float, fx1: float, fy1: float):
    west, south, east, north = frac_box(region, fx0, fy0, fx1, fy1).bounds
    return (*lonlat_of(region, (fx0 + fx1) / 2, (fy0 + fy1) / 2), east - west, north - south)


def part_pick(region: Box, name: str, hint: str) -> Pick:
    west, south, east, north = part(region, name).bounds
    lon, lat = transformer(region.crs, "EPSG:4326").transform(
        (west + east) / 2, (south + north) / 2
    )
    return Pick(float(lon), float(lat), max(east - west, north - south) / 2, hint)


def part(region: Box, name: str) -> Box:
    if name == "whole":
        return region
    west, south, east, north = region.bounds
    mx, my = (west + east) / 2, (south + north) / 2
    xs = (west, mx) if name.endswith("left") else (mx, east)
    ys = (my, north) if name.startswith("top") else (south, my)
    return Box(region.crs, (xs[0], ys[0], xs[1], ys[1]))


class Disputed(Sampler):
    def pick(self, ctx, n):
        df = ctx.labels
        if not len(df) or ctx.predicted_probs is None:
            return []
        key = ["lon", "lat"]
        newest = df.drop_duplicates(key, keep="last")
        counts = df.groupby(key).size()
        once = counts.loc[list(zip(newest["lon"], newest["lat"]))].to_numpy() == 1
        newest = newest[(newest["row"] >= 0) & once]
        rows = newest["row"].to_numpy(np.int64)
        P = np.nan_to_num(np.asarray(ctx.predicted_probs[rows], dtype=np.float32))
        wrong = newest[P.argmax(1) != newest["code"].to_numpy()]
        hint = "The map disagrees with this label."
        return [Pick(a, b, hint=hint) for a, b in zip(wrong["lon"], wrong["lat"])][: n // 2]


class Listed(Sampler):
    def __init__(self, points):
        self.points = [(float(lon), float(lat)) for lon, lat in points]

    def pick(self, ctx, n):
        done = {place(a, b) for a, b in zip(ctx.labels["lon"], ctx.labels["lat"])}
        keys = list(dict.fromkeys(place(lon, lat) for lon, lat in self.points))
        return [
            Pick(*p)
            for p in keys
            if p not in done
            and inside(ctx.region, *p)
            and has_data(ctx.dataset, *p, ctx.unit_m, ctx.region.crs)
        ]


class LeastSure(Sampler):
    def pick(self, ctx, n):
        if ctx.predicted_probs is None:
            return random_picks(ctx, n)
        rows = open_rows(ctx)
        if not len(rows):
            return []
        unc, _ = scores(ctx, rows)
        return [Pick(*ctx.places[r]) for r in rows[np.argsort(-unc, kind="stable")][: 2 * n]]


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = World(
        cfg.image,
        description=p.get("description", ""),
    )
    sites = [Listed(p["sites"])] if "sites" in p else []
    if sites and not p.get("maps"):
        unit_m = p.get("unit_m") or data.res
        classes = list(p["classes"])
        return Pipeline(cfg.name, classes, [data], samplers=sites, unit_m=unit_m, region=cfg.region)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder=UnitMeans(data, p.get("unit_m")),
        trainer=Forest(len(p["classes"])),
        samplers=sites or [Asker(), Disputed(), LeastSure()],
        region=cfg.region,
    )


PIPELINE = f"""import sys

sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / "examples")!r}]

from tests.fixtures.parts import build  # noqa: E402,F401
"""


def region_of(ds):
    return Box(ds.crs, ds.bounds)
