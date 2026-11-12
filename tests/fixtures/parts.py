# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Toy parts for the tests, written to the contracts in dira://contracts and kept plain: the
synthetic world GeoTIFF read with rasterio, each band's mean over a map pixel `[project] unit_m`
wide, a small random forest, and three samplers. `build` is the test pipeline; `write_project`
gives it a dira/ folder."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from dira import IO_LOCK, Dataset, Encoder, Layout, Pick, Pipeline, Sampler, Trainer
from dira.samplers import Sites, open_rows, random_picks, scores

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["water", "forest", "field", "built"]
COLORS = ["#1f77b4", "#2ca02c", "#bcbd22", "#7f7f7f"]
HUES = np.array([[40, 90, 200], [40, 160, 60], [200, 190, 80], [150, 150, 150]], dtype=np.float32)
PX = 4  # pixels per truth unit
UNIT_M = 10.0
DESCRIPTION = "Synthetic color image: four smooth land-cover regions whose hue follows the class."


def make_world(path: Path, size: int = 512, seed: int = 0, noise: float = 25.0) -> Path:
    """A hue-coded GeoTIFF of four smooth regions, and its truth per unit in truth.npy."""
    from tests.fixtures.rasters import write

    n = size // PX
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / n
    fields = [np.sin(2 * np.pi * (a * xx + b * yy) + c) for a, b, c in rng.uniform(-2, 2, (4, 3))]
    truth = np.argmax(np.stack(fields), axis=0).astype(np.int16)
    rgb = np.clip(HUES[truth] + rng.normal(0, noise, truth.shape + (3,)), 0, 255).astype(np.uint8)
    img = np.kron(rgb, np.ones((PX, PX, 1), dtype=np.uint8)).transpose(2, 0, 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, img, descriptions=("r", "g", "b"))
    np.save(path.with_name("truth.npy"), truth)
    return path


def layout(descriptions) -> tuple[list[str] | None, list[str]]:
    """(time_labels, bands) of a time-major stack named "{time}_{band}", else (None, the names)."""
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
            span(h)  # an ISO date or interval, else a ValueError
    except ValueError:
        return None, names
    return heads, [p[1] for p in parts[:b]]


class World(Dataset):
    """The synthetic world, read from its GeoTIFF."""

    name = "image"
    true_color = ("r", "g", "b")

    def __init__(self, path, description="", stretch=None):
        import rasterio

        with IO_LOCK, rasterio.open(path) as src:
            raw = src.read()
            arr = raw.astype(np.float32)
            if src.nodata is not None:
                arr[raw == src.nodata] = np.nan
            self.crs, self.res = src.crs, float(abs(src.res[0]))
            west, south, east, north = (float(v) for v in src.bounds)
            self.bounds = (west, south, east, north)
            self.time_labels, names = layout(src.descriptions)
        self.arr = arr.reshape(
            len(self.time_labels or [0]), len(names), *arr.shape[1:]
        )  # T, B, H, W
        self.bands = {n: n for n in names}
        self.description = description or DESCRIPTION
        self.stretch = tuple(stretch) if stretch else None
        if not {"r", "g", "b"} <= set(names):
            self.true_color = None  # ty: ignore[invalid-assignment]

    def read(self, lon, lat, width_m, bands=None, time_indices=None, px=None):
        from rasterio.warp import transform

        (x,), (y,) = transform("EPSG:4326", self.crs, [lon], [lat])
        n = max(1, round(width_m / self.res))
        west, _, _, north = self.bounds or (0.0, 0.0, 0.0, 0.0)
        col0 = math.floor((x - west) / self.res - n / 2 + 0.5)
        row0 = math.floor((north - y) / self.res - n / 2 + 0.5)
        steps = range(self.arr.shape[0]) if time_indices is None else list(time_indices)
        picks = [list(self.bands).index(b) for b in bands or self.bands]
        out = np.full((len(steps), len(picks), n, n), np.nan, np.float32)
        h, w = self.arr.shape[2:]
        r = slice(max(row0, 0), min(row0 + n, h))
        c = slice(max(col0, 0), min(col0 + n, w))
        if r.stop > r.start and c.stop > c.start:  # the window first, then dates and bands
            win = self.arr[:, :, r, c][list(steps)][:, picks]
            out[..., r.start - row0 : r.stop - row0, c.start - col0 : c.stop - col0] = win
        if px:  # nearest neighbour to px x px
            i = np.arange(px) * n // px
            out = out[..., i, :][..., i]
        return out


class UnitMeans(Encoder):
    """Each band's mean over a map pixel `pixel_m` wide (one input pixel by default)."""

    def __init__(self, ds: World, pixel_m=None):
        self.ds = ds
        self.px = max(1, round(float(pixel_m or ds.res) / ds.res))
        self.layout = Layout.over(ds.crs, ds.bounds, self.px * ds.res)
        self.calls: list[tuple[int, int, int, int]] = []

    def encode(self, row0, col0, rows, cols) -> np.ndarray:
        self.calls.append((row0, col0, rows, cols))
        ds = self.ds
        px = self.px
        planes = ds.arr.reshape(-1, *ds.arr.shape[2:])  # every band of every date
        b, h, w = planes.shape
        out = np.full((b, rows * px, cols * px), np.nan, np.float32)
        r0, c0 = row0 * px, col0 * px
        r1, c1 = min(r0 + rows * px, h), min(c0 + cols * px, w)
        if r1 > r0 and c1 > c0:
            out[:, : r1 - r0, : c1 - c0] = planes[:, r0:r1, c0:c1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # off the image: all NaN
            means = np.nanmean(out.reshape(b, rows, px, cols, px), axis=(2, 4))
        return means.reshape(b, rows * cols).T.astype(np.float32)


class Forest(Trainer):
    """A small random forest."""

    def __init__(self, n_estimators: int = 30):
        self.n_estimators = n_estimators

    def fit(self, X, y, w):
        from sklearn.ensemble import RandomForestClassifier

        rf = RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=1, random_state=0)
        return rf.fit(X, y, sample_weight=w)


ASK_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "hint": {"type": "string"}},
                "required": ["path", "hint"],
            },
        }
    },
    "required": ["tasks"],
}


class Asker(Sampler):
    """Asks an agent (`ctx.ask`) where to search once there is a map, and posts its answers as
    region tasks."""

    def pick(self, ctx, n):
        if ctx.predicted_probs is None:
            return []
        answer = ctx.ask(f"Where should {CLASSES} be labeled next?", ASK_SCHEMA) or {}
        return [Pick(view_path=t["path"], hint=t["hint"]) for t in answer.get("tasks", [])][:n]


class Disputed(Sampler):
    """Labeled places the map disagrees with, sent back once, up to half the batch."""

    def pick(self, ctx, n):
        df = ctx.labels
        if not len(df) or ctx.predicted_probs is None:
            return []
        key = ["lon", "lat"]
        newest = df[~df["dropped"]].drop_duplicates(key, keep="last")
        counts = df.groupby(key).size()
        once = counts.loc[list(zip(newest["lon"], newest["lat"]))].to_numpy() == 1
        newest = newest[(newest["label"] >= 0) & (newest["row"] >= 0) & once]
        rows = newest["row"].to_numpy(np.int64)
        P = np.nan_to_num(np.asarray(ctx.predicted_probs[rows], dtype=np.float32))
        wrong = newest[P.argmax(1) != newest["label"].to_numpy()]
        hint = "The map disagrees with this label."
        return [Pick(a, b, hint=hint) for a, b in zip(wrong["lon"], wrong["lat"])][: n // 2]


class LeastSure(Sampler):
    """The least certain mapped places; random ones before there is a map."""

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
        stretch=p.get("stretch"),
    )
    sites = [Sites([(lon, lat) for lon, lat in p["sites"]])] if "sites" in p else []
    if sites and not p.get("maps"):  # a run that only labels these points
        unit_m = p.get("unit_m") or data.res
        classes = list(p["classes"])
        return Pipeline(cfg.name, classes, [data], samplers=sites, unit_m=unit_m)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder=UnitMeans(data, p.get("unit_m")),
        trainer=Forest(),
        samplers=sites or [Asker(), Disputed(), LeastSure()],
    )


PIPELINE = f'''"""The test pipeline: the toy parts of tests/fixtures/parts.py."""

import sys

sys.path.insert(0, {str(ROOT)!r})

from tests.fixtures.parts import build  # noqa: E402,F401
'''


def write_project(project_dir: Path, image: Path, labelers: int = 8, max_iters: int = 3, **keys):
    """A dira/ folder for the toy pipeline on `image`."""
    from dira import config

    project_dir = Path(project_dir)
    project = {
        "name": "demo",
        "imagery": [str(Path(image).resolve())],
        "description": DESCRIPTION,
        "classes": CLASSES,
        "colors": COLORS,
        "unit_m": UNIT_M,
        "stretch": [0, 255],
        "labelers": int(labelers),
        "max_iters": int(max_iters),
    }
    config.save(project_dir, project=project | keys)
    cfg = config.load(project_dir)
    cfg.pipeline_path.write_text(PIPELINE)
    return cfg
