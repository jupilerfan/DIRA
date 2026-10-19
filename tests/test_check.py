# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check` tests each part of pipeline.py in order, and names the one that fails and the ones only a
live run tests."""

import numpy as np
import pytest

import dira
from dira import check, config, pipelinefile
from tests.fixtures.parts import PIPELINE

# the test pipeline written out, so a test can swap one part
PARTS = (
    PIPELINE
    + """
from dira import Pipeline  # noqa: E402
from tests.fixtures.parts import Disputed, Forest, Judge, LeastSure, UnitMeans, World  # noqa: E402


def build(cfg):
    p = cfg["project"]
    data = World(cfg.image, unit_m=p.get("unit_m"), tile_m=p.get("tile_m"))
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        subclasses=dict(p.get("subclasses", {})),
        datasets=[data],
        encoder=UnitMeans(data),
        trainer=Forest(),
        samplers=[Judge(), Disputed(), LeastSure()],
    )
"""
)


def test_the_test_pipeline_passes(project_dir):
    out = check.check(project_dir)
    assert out["ok"] and out["failed"] is None, out["errors"]
    assert out["dataset"]["side"] == 64 and out["dataset"]["n_tiles"] == 16
    assert out["encoder"]["shape"] == [64 * 64, 3] and out["encoder"]["nan_share"] == 0.0
    assert out["trainer"]["proba_shape"] == [40, 4]
    assert out["sampler"]["names"] == ["Judge", "Disputed", "LeastSure"]
    assert 1 <= out["sampler"]["picked"] <= out["sampler"]["asked"] == 10
    assert out["untested"] == ["labelers", "Judge", "Disputed"]  # they need the live run
    assert {"read_s", "view_s", "encode_s", "fit_s", "cv_s"} <= out["timings"].keys()
    assert out["timings"]["read_s"] < 0.5


def test_a_broken_part_is_named(project_dir):
    cfg = project_dir
    src = PARTS.replace("encoder=UnitMeans(data)", "encoder=Bad()")
    src += (
        "\n\nclass Bad:\n    def encode_all(self):\n        import numpy as np\n\n"
        "        return np.zeros((10, 3), np.float32)\n"
    )
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert not out["ok"] and out["failed"] == "encoder" and "encode_all" in out["errors"][0]


def test_parts_written_from_scratch_pass(project_dir):
    cfg = project_dir
    src = PARTS.replace("trainer=Forest()", "trainer=Nearest()")
    src = src.replace("LeastSure()]", "Random()]").replace(
        "encoder=UnitMeans(data)", "encoder=Ones(data)"
    )
    src += '''

import numpy as np  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

import dira.samplers  # noqa: E402


class Ones(dira.Encoder):
    """Three features of one."""

    def __init__(self, data):
        self.data = data

    def encode_all(self):
        return np.ones((self.data.n_units, 3), np.float32)


class Nearest(dira.Trainer):
    def fit(self, X, y, w):
        return KNeighborsClassifier(n_neighbors=1).fit(X, y)


class Random(dira.Sampler):
    def pick(self, ctx, n):
        units = dira.samplers.open_units(ctx)
        return [dira.samplers.Pick(int(u)) for u in ctx.rng.permutation(units)]
'''
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["pipeline"]["trainer"] == "Nearest" and out["encoder"]["shape"][1] == 3
    assert out["sampler"]["names"][-1] == "Random" and out["sampler"]["picked"] == 10
    assert np.isfinite(out["timings"]["fit_s"])


def test_a_fixed_site_list_anywhere_on_the_grid_passes(project_dir):
    cfg = project_dir
    src = PARTS.replace("samplers=[Judge(), Disputed(), LeastSure()]", "samplers=[Listed()]")
    src += """

import dira.samplers  # noqa: E402


class Listed(dira.Sampler):
    seeds = True

    def pick(self, ctx, n):
        return [dira.samplers.Pick(u) for u in (64 * 64 - 1, 64 * 64 - 70)]  # the last tile
"""
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["sampler"]["picked"] == 2


def test_an_old_case_py_is_named(project_dir):
    cfg = project_dir
    cfg.pipeline_path.rename(cfg.pipeline_path.with_name("case.py"))
    with pytest.raises(FileNotFoundError, match="case.py is now pipeline.py"):
        pipelinefile.load_pipeline(cfg)


@pytest.mark.parametrize(
    "line, old",
    [
        ("from dira import RasterDataset", True),
        ("from dira.samplers import UncertaintySampler", True),
        ("from dira.encoders.pixels import PixelStatsEncoder", True),
        ("from dira.samplers.uncertainty import UncertaintySampler", True),
        ("from dira import Encodr", False),
        ("from torchgeo.datasets import Sentinel2", False),
    ],
)
def test_only_a_part_dira_used_to_ship_is_called_moved(project_dir, line, old):
    project_dir.pipeline_path.write_text(line + "\n")
    with pytest.raises(ImportError) as exc:
        pipelinefile.load_pipeline(project_dir)
    assert ("paste the parts you use into pipeline.py" in str(exc.value)) == old


@pytest.mark.parametrize("old", ["cell", "block"])
def test_a_pipeline_py_from_before_tiles_still_loads(project_dir, old):
    project_dir.pipeline_path.write_text(PARTS)
    ds = pipelinefile.load_pipeline(project_dir).dataset
    want = 16 if ds.tile_units == 8 else 8
    config.save(project_dir.project_dir, project={"tile_m": want * ds.unit_m})
    cfg = config.load(project_dir.project_dir)
    path = cfg.pipeline_path
    path.write_text(path.read_text().replace("tile_m", f"{old}_m"))
    assert pipelinefile.load_pipeline(cfg).dataset.tile_units == want


def test_subclasses_must_hang_off_a_class(tmp_path, world):
    from tests.conftest import make_project_dir

    cfg = make_project_dir(tmp_path / "a", world, subclasses={"meadow": ["hay"]})
    out = check.check(cfg)
    assert not out["ok"] and "subclasses of 'meadow': not a class" in out["errors"][0]
    cfg = make_project_dir(tmp_path / "b", world, subclasses={"field": ["hay", "water"]})
    out = check.check(cfg)
    assert not out["ok"] and "subclass 'water' is already a class" in out["errors"][0]


def test_a_pipeline_from_before_the_move_names_the_fix(project_dir):
    project_dir.pipeline_path.write_text("from dira import RasterDataset\n")
    with pytest.raises(ImportError, match="examples/dira_examples"):
        pipelinefile.load_pipeline(project_dir)


@pytest.mark.parametrize("parent", [dira.Encoder, dira.Trainer, dira.Sampler])
def test_a_part_without_its_method_cannot_be_made(parent):
    class Empty(parent):
        pass

    with pytest.raises(TypeError, match="abstract method"):
        Empty()
