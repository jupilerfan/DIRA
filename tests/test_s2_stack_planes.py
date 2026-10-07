# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The uint8 Sentinel-2 stack of the contracts and docs/datasets.md, put in place of `Sentinel2`
in the rendered dira/pipeline.py, undoes the quantization, inherits the `qc` tag columns, and
passes `check`."""

import re
from pathlib import Path

import numpy as np

from dira import check, config, pipelinefile
from dira.datasets import Sentinel2
from dira.mcp_server import CONTRACTS
from dira.pipelinefile import load_pipeline
from tests.fixtures import rasters
from tests.fixtures.rasters import S2_DATES as KEYS

DOCS = Path(__file__).resolve().parents[1] / "docs" / "datasets.md"


def documented_s2_stack() -> str:
    fence = "`" * 3
    pattern = rf"{fence}python\n(class S2Stack\(dira\.Sentinel2\):.*?){fence}"
    block = re.search(pattern, CONTRACTS, re.S)
    assert block, "the contracts resource lost its S2Stack example"
    assert block.group(1) in DOCS.read_text()  # the docs show the same class
    return block.group(1)


def test_uint8_stack_pipeline_reads_the_stack_and_passes_check(tmp_path):
    image = rasters.s2_stack(tmp_path / "s2.tif", quantized=True)
    home = tmp_path / "dira"
    project = {"image": str(image), "classes": ["maize", "other"], "dataset": "sentinel2"}
    config.save(home, project=project)
    cfg = config.load(home)
    text = pipelinefile.render(cfg)
    assert text.count("data = Sentinel2(") == 1
    text = text.replace("data = Sentinel2(", "data = S2Stack(")
    cfg.pipeline_path.write_text(
        f"{text}\n\nimport numpy as np\nimport dira\n\n\n{documented_s2_stack()}"
    )
    ds = load_pipeline(cfg).dataset
    assert type(ds).__name__ == "S2Stack" and isinstance(ds, Sentinel2)
    assert ds.times == KEYS and list(ds.bands) == ["b02", "b03", "b04", "b08"]
    assert ds.bands["b08"] == "NIR 842 nm" and ds.description.startswith("Sentinel-2 L2A")
    assert ds.true_color == ("b04", "b03", "b02") and ds.name == "sentinel2"
    assert tuple(ds.stretch) == (0.0, 0.3)
    scaled = ds.planes(np.array([[0, 1, 255]], dtype=np.uint8))
    assert np.isnan(scaled[0, 0]) and scaled[0, 1] == 0.0 and scaled[0, 2] == 1.0
    out = check.check(cfg)
    assert out["ok"], out["errors"]
    assert out["dataset"]["times"] == 3 and out["encoder"]["nan_values"] > 0
