# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sentinel-2 example pipeline undoes the uint8 quantization, inherits the `qc` tag columns
from `Sentinel2`, and passes `check` as dira/pipeline.py."""

import shutil
from pathlib import Path

import numpy as np

from dira import check, config
from dira.datasets import Sentinel2
from dira.pipelinefile import load_pipeline
from tests.fixtures import rasters
from tests.fixtures.rasters import S2_KEYS as KEYS

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "examples" / "pipeline_s2_stack.py"


def test_example_pipeline_reads_the_stack_and_passes_check(tmp_path):
    image = rasters.s2_stack(tmp_path / "s2.tif", quantized=True)
    home = tmp_path / "dira"
    config.save(home, project={"image": str(image), "classes": ["maize", "other"]})
    cfg = config.load(home)
    home.mkdir(exist_ok=True)
    shutil.copy(EXAMPLE, cfg.pipeline_path)
    ds = load_pipeline(cfg).dataset
    assert isinstance(ds, Sentinel2)
    assert ds.times == KEYS and list(ds.bands) == ["b02", "b03", "b04", "b08"]
    assert ds.bands["b08"] == "NIR 842 nm" and ds.description.startswith("Sentinel-2 L2A")
    assert ds.true_color == ("b04", "b03", "b02") and ds.name == "sentinel2"
    assert tuple(ds.stretch) == (0.0, 0.3)
    scaled = ds.planes(np.array([[0, 1, 255]], dtype=np.uint8))
    assert np.isnan(scaled[0, 0]) and scaled[0, 1] == 0.0 and scaled[0, 2] == 1.0
    out = check.check(cfg)
    assert out["ok"], out["errors"]
    assert out["dataset"]["times"] == 3 and out["encoder"]["nan_cells"] > 0
