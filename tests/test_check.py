# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import re

import numpy as np
import pytest

import dira
from dira import check, config
from tests.fixtures.parts import PIPELINE

PARTS = (
    PIPELINE
    + """
from dira import Pipeline  # noqa: E402
from tests.fixtures.parts import Asker, Disputed, Forest, LeastSure, UnitMeans, World  # noqa: E402


def build(cfg):
    p = cfg["project"]
    data = World(cfg.image)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        datasets=[data],
        encoder=UnitMeans(data, p.get("unit_m")),
        trainer=Forest(len(p["classes"])),
        samplers=[Asker(), Disputed(), LeastSure()],
        region=cfg.region,
    )
"""
)


def test_the_test_pipeline_passes(project_dir):
    out = check.check(project_dir)
    assert out["ok"] and out["failed"] is None, out["errors"]
    assert out["pipeline"]["unit_m"] == 10.0 and out["dataset"]["region_m"] == 640.0
    assert out["encoder"]["shape"] == [64 * 64, 3] and out["encoder"]["nan_share"] == 0.0
    assert out["encoder"]["layout"] == [64, 64] and out["encoder"]["windows"] == 1
    assert out["trainer"]["proba_shape"] == [40, 4]
    assert out["sampler"]["names"] == ["0:Asker", "1:Disputed", "2:LeastSure"]
    assert 1 <= out["sampler"]["picked"] <= out["sampler"]["asked"] == 10
    assert out["untested"] == ["labelers", "0:Asker", "1:Disputed"]
    assert {"read_s", "view_s", "encode_s", "fit_s"} <= out["timings"].keys()
    assert out["timings"]["read_s"] < 0.5


DOUBLED = """

import numpy as np


class Bad(World):
    def read(self, box, bands=None, dates=None, **size):
        a, labels = World.read(self, box, bands, None, **size)
        return np.concatenate([a, a]), labels + labels
"""
BROKEN = {
    "encoder": (
        ('encoder=UnitMeans(data, p.get("unit_m"))', "encoder=Bad()"),
        """

class Bad:
    def encode(self, row0, col0, rows, cols):
        import numpy as np

        return np.zeros((rows * cols, 3), np.float32)
""",
        "pipeline",
        "layout",
    ),
    "ignores_dates": (
        ("data = World(cfg.image)", "data = Dated(cfg.image)"),
        DOUBLED
        + """

class Dated(Bad):
    def dates(self):
        return ["2024-06-01", "2024-06-15"]

    def read(self, box, bands=None, dates=None, **size):
        return Bad.read(self, box, bands, dates, **size)[0], self.dates()
""",
        "dataset",
        r"dates=\['2024-06-15'\]\) -> \(2, 1,",
    ),
    "undated_series": (
        ("data = World(cfg.image)", "data = Bad(cfg.image)"),
        DOUBLED,
        "dataset",
        r"returns 2 steps \(\['', ''\]\), but dates\(\) lists none",
    ),
    "color": (
        ("data = World(cfg.image)", "data = Bad(cfg.image)"),
        """

class Bad(World):
    color = ("nir",)
""",
        "dataset",
        r"color \('nir',\) must name one or three of",
    ),
    "one_dimension": (
        ("data = World(cfg.image)", "data = Bad(cfg.image)"),
        """

class Bad(World):
    def read(self, box, bands=None, dates=None, *, width=None, height=None):
        if (width is None) != (height is None):
            raise RuntimeError("dimensions must be paired")
        return World.read(self, box, bands, dates, width=width, height=height)
""",
        "dataset",
        "single output dimension.*RuntimeError",
    ),
    "trainer": (
        ('trainer=Forest(len(p["classes"]))', "trainer=Bad()"),
        """

import numpy as np  # noqa: E402


class Halves:
    def predict_proba(self, F):
        return np.full((len(F), 2), 0.5, np.float32)


class Bad:
    def fit(self, labels, encoder):
        return Halves()
""",
        "trainer",
        r"predict_proba -> \(40, 2\)",
    ),
}


@pytest.mark.parametrize("kind", BROKEN)
def test_a_broken_part_is_named(project_dir, kind):
    (old, new), source, failed, match = BROKEN[kind]
    project_dir.pipeline_path.write_text(PARTS.replace(old, new) + source)
    out = check.check(config.load(project_dir.project_dir))
    assert not out["ok"] and out["failed"] == failed, out
    assert re.search(match, out["errors"][0]), out["errors"]


def test_parts_written_from_scratch_pass(project_dir):
    cfg = project_dir
    src = PARTS.replace('trainer=Forest(len(p["classes"]))', "trainer=Nearest()")
    src = src.replace("LeastSure()]", "Random()]").replace(
        'encoder=UnitMeans(data, p.get("unit_m"))', "encoder=Ones(data)"
    )
    src += """

import numpy as np  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

import dira.samplers  # noqa: E402


class Ones(dira.Encoder):
    def __init__(self, data):
        self.layout = dira.Layout.over(data.crs, data.bounds, 10.0)

    def encode(self, row0, col0, rows, cols):
        return np.ones((rows * cols, 3), np.float32)


class Nearest(dira.Trainer):
    def fit(self, labels, encoder):
        lay = encoder.layout
        flats = lay.pixels([g.x for g in labels["geometry"]], [g.y for g in labels["geometry"]])
        X = np.concatenate([encoder.encode(*divmod(int(f), lay.width), 1, 1) for f in flats])
        return KNeighborsClassifier(n_neighbors=1).fit(X, labels["code"])


class Random(dira.Sampler):
    def pick(self, ctx, n):
        rows = dira.samplers.open_rows(ctx)
        return [dira.samplers.Pick(*ctx.places[r]) for r in ctx.rng.permutation(rows)]
"""
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["pipeline"]["trainer"] == "Nearest" and out["encoder"]["shape"][1] == 3
    assert out["sampler"]["names"][-1] == "2:Random" and out["sampler"]["picked"] == 10
    assert np.isfinite(out["timings"]["fit_s"])


def test_a_fixed_site_list_anywhere_in_the_region_passes(project_dir):
    cfg = project_dir
    src = PARTS.replace("samplers=[Asker(), Disputed(), LeastSure()]", "samplers=[Listed()]")
    src += """

import dira.samplers  # noqa: E402


class Listed(dira.Sampler):
    def pick(self, ctx, n):
        ds = ctx.dataset
        lay = dira.Layout.over(ds.crs, ds.bounds, ctx.unit_m)
        return [dira.samplers.Pick(*x) for x in lay.places([64 * 64 - 1, 64 * 64 - 70])]
"""
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["sampler"]["picked"] == 2 and out["sampler"]["first"] == 2


@pytest.mark.parametrize("no_pixel_centres", [False, True])
def test_sampler_check_uses_only_region_candidates(project_dir, no_pixel_centres):
    cfg = project_dir
    west, south, east, _ = cfg.region.bounds
    size = 2 if no_pixel_centres else (east - west) / 2
    region = dira.Box(cfg.region.crs, (east - size, south, east, south + size))
    config.save(cfg.project_dir, project={"region": region.as_dict()})
    src = PARTS.replace("samplers=[Asker(), Disputed(), LeastSure()]", "samplers=[Ranked()]")
    src += """

from dira import Pick, Sampler
from dira.samplers import random_picks


class Ranked(Sampler):
    def pick(self, ctx, n):
        if ctx.predicted_probs is None:
            return random_picks(ctx, n)
        assert len(ctx.places) == len(ctx.features) == len(ctx.predicted_probs)
        return [Pick(*point) for point in ctx.places[:n]]
"""
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["sampler"]["picked"] == out["sampler"]["first"] == 10
