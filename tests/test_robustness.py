# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""An iteration without labels does not end a run, and a stack's fixed patch spreads its steps."""

import json

import numpy as np
import pandas as pd

from dira import export, sample, train
from dira.memory import Memory


def test_an_iteration_without_labels_keeps_the_loop_going(synthetic_project):
    p = synthetic_project
    m = Memory(p.root)
    tid = m.add("label", "1/1/1", "system", 0, unit=650, meta={"tile": "r0c1"})
    m.pick([tid], "j0_00")
    m.done(tid, "j0_00", "label: unknown (low). fake abstain")
    p.write_labels(
        pd.DataFrame(
            {
                "unit": [650],
                "label": [-1],
                "confidence": ["low"],
                "reason": ["abstain"],
                "iteration": [0],
                "dropped": [False],
                "job": ["j0_00"],
            }
        )
    )
    out = train.train(p)
    assert out["n_labels"] == 0 and out["degenerate"] and out["cv_f1"] is None
    it = p.it_dir(0)
    assert (np.load(it / "map_class.npy") == -1).all() and len(
        pd.read_parquet(it / "oof.parquet")
    ) == 0
    rows = [p.pipeline.site(u) for u in (7, 9)]  # no model: plain sites
    assert all(set(r) == {"tile", "lat", "lon"} for r in rows)
    p.write_labels(
        pd.DataFrame(
            {
                c: []
                for c in ("unit", "label", "confidence", "reason", "iteration", "dropped", "job")
            }
        )
    )
    assert set(p.pipeline.site(7)) == {"tile", "lat", "lon"}  # jobs all failed
    p.meta["constants"]["iters_per_epoch"] = 0
    assert not p.judged
    nx = sample.sample(p)
    assert not (p.it_dir(0) / "judge.json").exists()
    assert not nx["stop"] and nx["n_reviews"] == 0 and len(nx["new_sites"]) == p.k["batch_size"]
    assert not any(np.isin(nx["new_sites"], [650]))
    exported = export.export(p, 0)
    assert json.loads((p.root / "project.json").read_text())["iteration"] == 1
    report = open(exported["report"]).read()
    assert "| 0 | 0 |" in report
