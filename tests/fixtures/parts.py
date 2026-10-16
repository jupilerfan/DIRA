# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Toy parts for the tests, written to the contracts in dira://contracts and kept plain: the
synthetic world GeoTIFF read with rasterio (and a tiled view of it whose tiles arrive over
time), each band's mean over a unit, a small random forest, and three samplers. `build` is the
test pipeline; `write_project` gives it a dira/ folder."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np

from dira import IO_LOCK, Dataset, Encoder, Pick, Pipeline, Sampler, Trainer
from dira.samplers import open_units, scores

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
    """(times, bands) of a time-major stack named "{time}_{band}", else (None, the names)."""
    from dira.dataset import iso_time

    names = [d or f"b{i + 1}" for i, d in enumerate(descriptions)]
    parts = [d.rsplit("_", 1) for d in names]
    heads = list(dict.fromkeys(p[0] for p in parts if len(p) == 2))
    if len(heads) < 2 or len(names) % len(heads) or any(len(p) < 2 for p in parts):
        return None, names
    b = len(names) // len(heads)
    if [p[1] for p in parts] != [p[1] for p in parts[:b]] * len(heads):
        return None, names
    try:
        return [iso_time(h) for h in heads], [p[1] for p in parts[:b]]
    except ValueError:
        return None, names


class World(Dataset):
    """The synthetic world, read from its GeoTIFF."""

    name = "image"
    true_color = ("r", "g", "b")

    def __init__(self, path, unit_m=None, tile_m=None, description="", stretch=None):
        import rasterio

        with IO_LOCK, rasterio.open(path) as src:
            raw = src.read()
            arr = raw.astype(np.float32)
            if src.nodata is not None:
                arr[raw == src.nodata] = np.nan
            self.crs, self.res = src.crs, float(abs(src.res[0]))
            west, south, east, north = (float(v) for v in src.bounds)
            self.bounds = (west, south, east, north)
            self.times, names = layout(src.descriptions)
        self.arr = arr.reshape(len(self.times or [0]), len(names), *arr.shape[1:])  # T, B, H, W
        self.bands = {n: n for n in names}
        self.unit_m = float(unit_m or self.res)
        self.tile_m = tile_m
        self.description = description or DESCRIPTION
        self.stretch = tuple(stretch) if stretch else None
        if not {"r", "g", "b"} <= set(names):
            self.true_color = None  # ty: ignore[invalid-assignment]

    def read(self, lon, lat, width_m, bands=None, times=None, px=None):
        from rasterio.warp import transform

        (x,), (y,) = transform("EPSG:4326", self.crs, [lon], [lat])
        n = max(1, round(width_m / self.res))
        west, _, _, north = self.bounds or (0.0, 0.0, 0.0, 0.0)
        col0 = math.floor((x - west) / self.res - n / 2 + 0.5)
        row0 = math.floor((north - y) / self.res - n / 2 + 0.5)
        steps = range(self.arr.shape[0]) if times is None else list(times)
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


class TiledWorld(World):
    """The synthetic world as tiles that arrive over time: the ids listed in arrived.json beside
    the GeoTIFF, or every tile."""

    tiled = True

    def __init__(self, path, **kw):
        super().__init__(path, **kw)
        self.listing = Path(path).with_name("arrived.json")
        self.arrived: list[str] = []
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        every = Dataset.tile_ids(self)
        ids = set(json.loads(self.listing.read_text())) if self.listing.exists() else set(every)
        now = [t for t in every if t in ids]
        if now != self.arrived:
            self.arrived, self.epoch = now, self.epoch + 1

    def tile_ids(self) -> list[str]:
        return list(self.arrived)

    def tile_index(self, units) -> np.ndarray:
        every = Dataset.tile_ids(self)
        lut = np.full(len(every), -1, dtype=np.int64)
        lut[[every.index(t) for t in self.arrived]] = np.arange(len(self.arrived))
        return lut[Dataset.tile_index(self, units)]

    def tile_of(self, units) -> np.ndarray:
        return np.array([*self.arrived, None], dtype=object)[self.tile_index(units)]

    def units_of_tiles(self, tiles) -> np.ndarray:
        arrived = set(self.arrived)
        return super().units_of_tiles([t for t in tiles if t in arrived])

    def valid_at(self, units) -> np.ndarray:
        return super().valid_at(units) & (self.tile_index(units) >= 0)

    def version(self, row0, col0, rows, cols) -> str:
        return f"world|{self.epoch}"

    def grid_spec(self) -> dict:
        return {"side": int(self.side), "unit_m": float(self.unit_m)}


class UnitMeans(Encoder):
    """Each band's mean over a unit."""

    def __init__(self, ds: World):
        self.ds = ds
        self._grid: np.ndarray | None = None

    def grid(self) -> np.ndarray:
        """(side, side, bands) of unit means, NaN off the imagery."""
        if self._grid is None:
            ds = self.ds
            px, side = max(1, round(ds.unit_m / ds.res)), int(ds.side)
            planes = ds.arr.reshape(-1, *ds.arr.shape[2:])  # every band of every date
            b, h, w = planes.shape
            full = np.full((b, side * px, side * px), np.nan, np.float32)
            full[:, : min(h, side * px), : min(w, side * px)] = planes[:, : side * px, : side * px]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # padding: all NaN
                means = np.nanmean(full.reshape(b, side, px, side, px), axis=(2, 4))
            self._grid = means.transpose(1, 2, 0).astype(np.float32)
        return self._grid

    def encode_all(self) -> np.ndarray:
        g = self.grid()
        return g.reshape(-1, g.shape[2])

    def encode_box(self, row0, col0, rows, cols) -> np.ndarray:
        g = self.grid()
        out = np.full((rows, cols, g.shape[2]), np.nan, np.float32)
        r0, c0 = max(row0, 0), max(col0, 0)
        r1, c1 = min(row0 + rows, g.shape[0]), min(col0 + cols, g.shape[1])
        if r1 > r0 and c1 > c0:
            out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = g[r0:r1, c0:c1]
        return out.reshape(-1, g.shape[2])

    def version(self, row0, col0, rows, cols) -> str:
        return f"means|{self.ds.version(row0, col0, rows, cols)}"


class Forest(Trainer):
    """A small random forest."""

    def __init__(self, n_estimators: int = 30):
        self.n_estimators = n_estimators

    def fit(self, X, y, w):
        from sklearn.ensemble import RandomForestClassifier

        rf = RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=1, random_state=0)
        return rf.fit(X, y, sample_weight=w)


class Judge(Sampler):
    """The judge reviews the map and posts areas to search."""

    judge = True

    def pick(self, ctx, n):
        from dira import judge

        return [] if ctx.project is None else judge.picks(ctx.project, n)


class Disputed(Sampler):
    """Reviews of the labels the cross-validated model disputes."""

    def pick(self, ctx, n):
        import pandas as pd

        from dira.train import mistakes

        p = ctx.project
        oof = None if p is None else p.it_dir() / "oof.parquet"
        if oof is None or not len(ctx.labels) or not p.ablation["mistakes"] or not oof.exists():
            return []
        classes = p.pipeline.classes
        cap = round(p.k["similarity_uncertainty_split"] * p.k["batch_size"])
        out = []
        for r in mistakes(pd.read_parquet(oof)).head(cap).to_dict("records"):
            meta = {
                "review": True,
                "label": classes[int(r["label"])],
                "model": classes[int(r["predicted"])],
                "oof_confidence": round(float(r["confidence"]), 3),
                "labeler_reason": None,
            }
            out.append(Pick(int(r["unit"]), meta=meta))
        return out


class LeastSure(Sampler):
    """The least certain units."""

    def pick(self, ctx, n):
        units = open_units(ctx)
        if not len(units):
            return []
        unc, _ = scores(ctx, units)
        return [Pick(int(u)) for u in units[np.argsort(-unc, kind="stable")][: 2 * n]]


def build(cfg) -> Pipeline:
    p = cfg["project"]
    kind = TiledWorld if p.get("tiled") else World
    data = kind(
        cfg.image,
        unit_m=p.get("unit_m"),
        tile_m=p.get("tile_m"),
        description=p.get("description", ""),
        stretch=p.get("stretch"),
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        subclasses=dict(p.get("subclasses", {})),
        datasets=[data],
        encoder=UnitMeans(data),
        trainer=Forest(),
        samplers=[Judge(), Disputed(), LeastSure()],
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
