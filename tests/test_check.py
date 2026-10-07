# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`check` accepts the demo pipeline, names a broken encoder, and accepts a custom trainer."""

import numpy as np
import pytest

from dira import check, config, pipelinefile


def test_demo_pipeline_passes_with_timings(project_dir):
    out = check.check(project_dir)
    assert out["ok"], out["errors"]
    assert out["dataset"]["side"] == 64 and out["dataset"]["n_tiles"] == 16
    assert out["encoder"]["shape"] == [64 * 64, 9] and out["encoder"]["nan_share"] == 0.0
    assert out["trainer"]["proba_shape"] == [40, 4]
    o = out["sampler"]  # the loop's spacing rule keeps picks 140 m apart inside four tiles
    assert o["names"] == ["JudgeSampler", "MistakeSampler", "UncertaintySampler"]
    assert 1 <= o["picked"] <= o["asked"] == 10
    assert {"read_s", "view_s", "encode_s", "fit_s", "cv_s"} <= out["timings"].keys()
    assert out["timings"]["read_s"] < 0.5


def test_wrong_encoder_shape_is_named(project_dir):
    cfg = project_dir
    src = cfg.pipeline_path.read_text().replace(
        "encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir)", "encoder=Bad()"
    )
    src += (
        "\n\nclass Bad:\n    def encode_all(self):\n        import numpy as np\n\n"
        "        return np.zeros((10, 3), np.float32)\n"
    )
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert (
        not out["ok"]
        and out["errors"][0].startswith("encoder:")
        and "encode_all" in out["errors"][0]
    )


def test_custom_trainer_and_encoder_pass(project_dir):
    cfg = project_dir
    src = cfg.pipeline_path.read_text()
    src = src.replace("trainer=RandomForestTrainer(n_estimators=50)", "trainer=Nearest()")
    src = src.replace("UncertaintySampler()]", "Random()]")
    src = src.replace(
        "encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir)", "encoder=Means(data)"
    )
    src += """

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

import dira.samplers


class Means:
    def __init__(self, data):
        self.data = data

    def encode_all(self):
        from dira.encoders.pixels import PixelStatsEncoder

        return PixelStatsEncoder(self.data).encode_all()[:, :3]


class Nearest:
    def fit(self, X, y, w):
        return KNeighborsClassifier(n_neighbors=1).fit(X, y)


class Random:
    def pick(self, ctx, n):
        units = dira.samplers.open_units(ctx)
        return [dira.samplers.Pick(int(u)) for u in ctx.rng.permutation(units)]
"""
    cfg.pipeline_path.write_text(src)
    out = check.check(config.load(cfg.project_dir))
    assert out["ok"], out["errors"]
    assert out["pipeline"]["trainer"] == "Nearest" and out["encoder"]["shape"][1] == 3
    assert out["sampler"]["names"][-1] == "Random" and out["sampler"]["picked"] == 10
    assert np.isfinite(out["timings"]["fit_s"])


def test_an_old_case_py_is_named_not_overwritten(project_dir):
    cfg = project_dir
    cfg.pipeline_path.rename(cfg.pipeline_path.with_name("case.py"))
    with pytest.raises(FileNotFoundError, match="case.py is now pipeline.py"):
        pipelinefile.load_pipeline(cfg)
    with pytest.raises(FileNotFoundError, match="case.py is now pipeline.py"):
        pipelinefile.write_template(cfg)
    assert not cfg.pipeline_path.exists()
    assert pipelinefile.write_template(cfg, force=True) and cfg.pipeline_path.exists()


@pytest.mark.parametrize("old", ["cell", "block"])
def test_a_pipeline_py_from_before_tiles_still_loads(project_dir, old):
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
