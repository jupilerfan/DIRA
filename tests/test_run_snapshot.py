# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json

import pytest

from dira import config, mcp_server, runctl
from dira import labels as lab
from dira.run import Run
from tests.fixtures.synthetic_run import label_rows


def test_a_run_keeps_its_pipeline(synthetic_run, project_dir, monkeypatch):
    p, cfg = synthetic_run, project_dir
    first, *rest = p.meta["classes"]
    lay = p.layout
    lab.save(p.root / lab.FILE, label_rows(lay.places([0]), [0], p.pipeline.classes))

    config.save(cfg.project_dir, project={"classes": [*rest, first]})
    reopened = Run(p.root)
    assert reopened.pipeline.classes[0] == first
    assert reopened.labels()["label"].tolist() == [first]
    with pytest.raises(RuntimeError, match="different classes"):
        runctl.start(config.load(cfg.project_dir), iters=1)
    assert not runctl.locked(p.root)

    cfg.pipeline_path.write_text("def build(cfg):\n    raise RuntimeError('edited')\n")
    assert Run(p.root).layout == lay
    assert Run(p.root).drift(config.load(cfg.project_dir)) == ["classes", "pipeline.py"]

    monkeypatch.setenv("DIRA_HOME", str(cfg.project_dir))
    held = runctl.lock(p.root)
    try:
        with pytest.raises(Exception, match="is live"):
            mcp_server.setup(imagery=[str(cfg.image)], classes=["a", "b"])
    finally:
        held.close()
    out = mcp_server.setup(imagery=[str(cfg.image)], classes=["a", "b"])
    assert any("keeps the config" in w for w in out["warnings"])
    meta = json.loads((p.root / "run.json").read_text())
    (p.root / "run.json").write_text(json.dumps(meta | {"format": 4}))
    with pytest.raises(ValueError, match="older run format: start a new run"):
        runctl.start(config.load(cfg.project_dir), iters=1)
