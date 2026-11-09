# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib
from pathlib import Path

from dira import pipelinefile

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_demo_project_loads(tmp_path, monkeypatch):
    # CONTRIBUTING.md's real-run recipe starts from this project
    monkeypatch.syspath_prepend(str(EXAMPLES))
    demo = importlib.import_module("dira_examples.demo")

    world = demo.make_world(tmp_path / "demo.tif", size=64)
    cfg = demo.write_project(tmp_path / "dira", world, test=True)
    assert pipelinefile.load_pipeline(cfg).classes == demo.CLASSES


def test_a_geotiff_stack_reads_its_time_axis_from_the_time_labels_tag(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    raster = importlib.import_module("dira_examples.raster")

    labels = '["2024-06-01", "2024-07-01"]'
    got = raster.stack_layout([None] * 4, {"time_labels": labels, "bands": "red,nir"})
    assert got == (["2024-06-01", "2024-07-01"], ["red", "nir"])
    assert raster.stack_layout([None] * 4, {"times": labels, "bands": "red,nir"}) is None
