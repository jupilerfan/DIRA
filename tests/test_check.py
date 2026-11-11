# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check` tests each part of pipeline.py in order, and names the one that fails and the ones only a
live run tests."""

import numpy as np
import pytest

import dira
from dira import check, config
from tests.fixtures.parts import PIPELINE

# the test pipeline written out, so a test can swap one part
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
        trainer=Forest(),
        samplers=[Asker(), Disputed(), LeastSure()],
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
    assert out["sampler"]["names"] == ["Asker", "Disputed", "LeastSure"]
    assert 1 <= out["sampler"]["picked"] <= out["sampler"]["asked"] == 10
    assert out["untested"] == ["labelers", "Asker", "Disputed"]  # they need the live run
    assert {"read_s", "view_s", "encode_s", "fit_s"} <= out["timings"].keys()
    assert out["timings"]["read_s"] < 0.5


def test_a_broken_part_is_named(project_dir):
    cfg = project_dir
    src = PARTS.replace('encoder=UnitMeans(data, p.get("unit_m"))', "encoder=Bad()")
    src += (
        "\n\nclass Bad:\n    def encode(self, row0, col0, rows, cols):\n"
        "        import numpy as np\n\n"
        "        return np.zeros((rows * cols, 3), np.float32)\n"
    )
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert not out["ok"] and out["failed"] == "pipeline" and "layout" in out["errors"][0]


def test_parts_written_from_scratch_pass(project_dir):
    cfg = project_dir
    src = PARTS.replace("trainer=Forest()", "trainer=Nearest()")
    src = src.replace("LeastSure()]", "Random()]").replace(
        'encoder=UnitMeans(data, p.get("unit_m"))', "encoder=Ones(data)"
    )
    src += '''

import numpy as np  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

import dira.samplers  # noqa: E402


class Ones(dira.Encoder):
    """Three features of one."""

    def __init__(self, data):
        self.layout = dira.Layout.over(data.crs, data.bounds, 10.0)

    def encode(self, row0, col0, rows, cols):
        return np.ones((rows * cols, 3), np.float32)


class Nearest(dira.Trainer):
    def fit(self, X, y, w):
        return KNeighborsClassifier(n_neighbors=1).fit(X, y)


class Random(dira.Sampler):
    def pick(self, ctx, n):
        rows = dira.samplers.open_rows(ctx)
        return [dira.samplers.Pick(*ctx.places[r]) for r in ctx.rng.permutation(rows)]
'''
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["pipeline"]["trainer"] == "Nearest" and out["encoder"]["shape"][1] == 3
    assert out["sampler"]["names"][-1] == "Random" and out["sampler"]["picked"] == 10
    assert np.isfinite(out["timings"]["fit_s"])


def test_a_fixed_site_list_anywhere_in_the_region_passes(project_dir):
    cfg = project_dir
    src = PARTS.replace("samplers=[Asker(), Disputed(), LeastSure()]", "samplers=[Listed()]")
    src += """

import dira.samplers  # noqa: E402


class Listed(dira.Sampler):
    def first(self, ctx, n):
        ds = ctx.dataset
        lay = dira.Layout.over(ds.crs, ds.bounds, ctx.unit_m)
        return [dira.samplers.Pick(*x) for x in lay.places([64 * 64 - 1, 64 * 64 - 70])]

    pick = first
"""
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["sampler"]["picked"] == 2 and out["sampler"]["first"] == 2


@pytest.mark.parametrize("parent", [dira.Encoder, dira.Trainer, dira.Sampler])
def test_a_part_without_its_method_cannot_be_made(parent):
    class Empty(parent):
        pass

    with pytest.raises(TypeError, match="abstract method"):
        Empty()
