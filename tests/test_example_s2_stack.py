# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sentinel-2 example pipeline scales quantized reflectance, reads quality from the `qc` tag,
and passes `check` as dira/pipeline.py."""

import json
import shutil
from pathlib import Path

import numpy as np

from dira import check, config
from dira.pipelinefile import load_pipeline
from dira.raster import RasterDataset
from tests.fixtures import rasters

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "examples" / "pipeline_s2_stack.py"
KEYS = ["2023_bw06", "2023_bw07", "2023_bw08"]
BANDS = ["B02", "B03", "B04", "B08"]


def s2_stack(path: Path) -> Path:
    rng = np.random.default_rng(5)
    data = (rng.random((12, 64, 64)) * 60 + 20).astype(np.uint8)
    data[8:, :32, :32] = 0  # the last biweek is half cloud
    qc = {
        KEYS[0]: {"n_scenes": 2, "valid_frac": 0.8},
        KEYS[1]: {"n_scenes": 4, "valid_frac": 0.97},
        KEYS[2]: {"n_scenes": 1, "valid_frac": 0.5},
    }
    names = tuple(f"{k}_{b}" for k in KEYS for b in BANDS)
    tags = {"qc": json.dumps(qc), "bands": json.dumps(BANDS), "biweeks": json.dumps(KEYS)}
    return rasters.write(path, data, res=10.0, nodata=0, tiled=True, descriptions=names, tags=tags)


def test_example_pipeline_reads_the_stack_and_passes_check(tmp_path):
    image = s2_stack(tmp_path / "s2.tif")
    home = tmp_path / "dira"
    config.save(home, project={"image": str(image), "classes": ["maize", "other"]})
    cfg = config.load(home)
    home.mkdir(exist_ok=True)
    shutil.copy(EXAMPLE, cfg.pipeline_path)
    ds = load_pipeline(cfg).dataset
    assert isinstance(ds, RasterDataset)
    assert ds.times == KEYS and list(ds.bands) == ["b02", "b03", "b04", "b08"]
    assert ds.true_color == ("b04", "b03", "b02") and ds.name == "sentinel2"
    scaled = ds.planes(np.array([[0, 1, 255]], dtype=np.uint8))
    assert np.isnan(scaled[0, 0]) and scaled[0, 1] == 0.0 and scaled[0, 2] == 10000.0
    assert ds.default_times(0) == [1]  # the highest valid_frac, not the mask's share
    assert ds.quality(0) == {"scenes": [2, 4, 1], "valid": [0.8, 0.97, 0.5]}
    out = check.check(cfg)
    assert out["ok"], out["errors"]
    assert out["dataset"]["times"] == 3 and out["encoder"]["nan_cells"] > 0
