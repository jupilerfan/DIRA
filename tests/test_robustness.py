# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""An iteration without labels does not end a run, and a stack's fixed patch spreads its steps."""

import json

import numpy as np
import pandas as pd

from dira import export, sample, train
from dira.core import place
from dira.memory import Memory


def test_an_iteration_without_labels_keeps_the_loop_going(synthetic_project):
    p = synthetic_project
    m = Memory(p.root)
    here = place(*p.layout.places([650])[0])
    tid = m.add("label", "1/1/1", "system", 0, at=here)
    m.claim(tid, "j0_00")
    m.done(tid, "j0_00", "label: unknown (low). fake abstain")
    p.write_labels(
        pd.DataFrame(
            {
                "lon": [here[0]],
                "lat": [here[1]],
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
    assert out["n_labels"] == 0 and out["mean_uncertainty"] is None and out["changed"] is None
    it = p.it_dir(0)
    assert len(np.load(it / "map_class.npy")) == 0 and (it / "train.json").exists()
    nx = sample.sample(p)  # an empty map: the samplers pick as before any map
    assert nx["n_relabel"] == 0 and len(nx["new_sites"]) == p.settings["batch_size"]
    assert list(here) not in nx["new_sites"]
    exported = export.export(p, 0)
    assert json.loads((p.root / "project.json").read_text())["iteration"] == 1
    report = open(exported["report"]).read()
    assert "| 0 | 0 |" in report
