# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The train step fits and predicts; map change between iterations drives the stop rule."""

import numpy as np
import pandas as pd

from dira import domain
from dira.stop import stop_check
from tests.fixtures.parts import Forest
from tests.fixtures.synthetic_project import write_history


def test_map_change_counts_units_mapped_in_both_maps(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    n = 10
    old = np.array([0, 0, 1, 1, 2, 2, -1, -1, 0, 1])
    new = np.array([0, 1, 1, 1, 2, 0, 3, -1, -1, 1])
    for d, mc in ((a, old), (b, new)):
        domain.save(d, None, mc, np.zeros(n), probs=np.zeros((n, 4)))
    assert domain.changed(a, b) == 2 / 7  # 7 units mapped in both, 2 changed class
    assert domain.changed(a, tmp_path / "none") is None
    domain.save(b, np.array([1, 2, 5]), np.array([1, 1, 2]), np.zeros(3), probs=np.zeros((3, 4)))
    assert domain.changed(a, b) == 1 / 3  # a tiled map: only its domain units count


def test_stop_rule(synthetic_project):
    p = synthetic_project
    p.meta["constants"]["max_iters"] = 10  # the fixture's 3 would fire first
    p.write_labels(
        pd.DataFrame(
            {
                "unit": [1, 2],
                "label": [0, 1],
                "confidence": ["high"] * 2,
                "reason": ["", ""],
                "iteration": [0, 0],
                "dropped": [False, False],
            }
        )
    )
    write_history(p, [None, 0.002, 0.004])
    assert not stop_check(p)["stop"]  # iteration 0 has nothing to compare with
    write_history(p, [None, 0.3, 0.002, 0.004, 0.009])
    out = stop_check(p)
    assert out["stop"] and "under 1% of the map changed for 3 iterations" in out["reason"]
    write_history(p, [None, 0.002, 0.004, 0.02])
    assert stop_check(p)["reason"] == "the map is still changing"
    p.meta["constants"]["early_stop"] = False
    write_history(p, [None, 0.002, 0.004, 0.009])
    assert not stop_check(p)["stop"]
    p.meta["constants"]["n_max"] = 2
    assert "label budget" in stop_check(p)["reason"]


def test_confidence_factor_and_weighted_fit():
    from dira.train import confidence_factor, fit_model

    table = {"high": 1.0, "medium": 0.6, "low": 0.3}
    w = confidence_factor(pd.Series(["high", None, "low", "weird", float("nan")]), table)
    assert np.allclose(w, [1.0, 0.6, 0.3, 0.6, 0.6])
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (20, 3)), rng.normal(4, 1, (20, 3))])
    y = np.repeat([0, 1], 20)
    m = fit_model(Forest(n_estimators=10), X, y, 2, np.full(40, 0.5, np.float32))
    assert m.predict_proba(X).shape == (40, 2)
