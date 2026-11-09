# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A run keeps the pipeline it was created with: later edits to config.toml or pipeline.py do not
change what its saved labels mean, and resuming under changed settings is refused."""

import json

import pandas as pd
import pytest

from dira import config, export, mcp_server, runctl
from dira.project import Project


def test_a_run_keeps_its_pipeline(synthetic_project, project_dir, tmp_path, monkeypatch):
    p, cfg = synthetic_project, project_dir
    first, *rest = p.meta["classes"]
    lay = p.layout
    lon, lat = lay.places([0])[0]
    row = {"lon": [lon], "lat": [lat], "label": [0], "confidence": "high", "reason": "r"}
    row["iteration"] = 0
    p.write_labels(pd.DataFrame(row | {"dropped": False, "job": "j0_00"}))

    # reordered classes: saved code 0 still exports as the class it was
    config.save(cfg.project_dir, project={"classes": [*rest, first]})
    reopened = Project(p.root)
    assert reopened.pipeline.classes[0] == first
    out = export.write_labels(reopened, tmp_path / "labels.geojson")
    assert json.loads(out.read_text())["features"][0]["properties"]["class"] == first
    with pytest.raises(RuntimeError, match="different classes"):
        runctl.start(config.load(cfg.project_dir), iters=1)
    assert not runctl.locked(p.root)

    # an edited pipeline.py never reaches the existing run, and resuming under it is refused too
    cfg.pipeline_path.write_text("def build(cfg):\n    raise RuntimeError('edited')\n")
    assert Project(p.root).layout == lay
    assert Project(p.root).drift(config.load(cfg.project_dir)) == ["classes", "pipeline.py"]

    # setup refuses a live run, and notes an idle one
    monkeypatch.setenv("DIRA_HOME", str(cfg.project_dir))
    held = runctl.lock(p.root)
    try:
        with pytest.raises(Exception, match="is live"):
            mcp_server.setup(imagery=[str(cfg.image)], classes=["a", "b"])
    finally:
        held.close()
    out = mcp_server.setup(imagery=[str(cfg.image)], classes=["a", "b"])
    assert any("keeps the settings" in w for w in out["warnings"])


def test_a_run_saved_with_constants_still_has_its_settings(synthetic_project):
    p = synthetic_project
    saved = dict(p.settings)
    p.meta["constants"] = p.meta.pop("settings")  # how runs saved them before the rename
    p.save()
    old = Project(p.root)
    assert old.settings == saved and "constants" not in old.meta
    old.save()
    assert json.loads((p.root / "project.json").read_text())["settings"] == saved
