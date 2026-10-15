# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Sampling stays off eval tiles; CV flags degenerate input; stop needs three flat steps."""

import numpy as np
import pandas as pd

from dira import loop
from dira.memory import Memory
from dira.samplers import seed
from dira.stop import stop_check
from dira.train import cross_validate, despeckle_3x3, mistakes
from tests.fixtures.parts import Forest
from tests.fixtures.synthetic_project import write_history


def test_seed_puts_one_site_in_each_of_batch_size_tiles(synthetic_project):
    p = synthetic_project
    out = loop.seed(p)
    ds = p.pipeline.dataset
    assert len(out["tiles"]) == p.k["batch_size"] and set(out["tiles"]) <= set(ds.tile_ids())
    assert len(out["sites"]) == p.k["batch_size"] == len(out["tasks"])
    assert sorted(ds.tile_of(out["sites"])) == sorted(out["tiles"])  # one site per tile
    posted = Memory(p.root).tasks("open")
    assert [x.id for x in posted] == out["tasks"] and {x.kind for x in posted} == {"label"}
    assert {x.creator for x in posted} == {"seed"}
    assert sorted(x.unit or -1 for x in posted) == sorted(out["sites"])
    assert all(
        x.iteration == 0 and x.creator == "seed" and "predicted" not in x.meta for x in posted
    )


def test_seed_skips_empty_tiles_and_goes_round_again(synthetic_project, monkeypatch):
    p = synthetic_project
    cls = p.pipeline.dataset.__class__
    original = cls.units_of_tiles
    keep = {"r0c0", "r2c3"}
    monkeypatch.setattr(
        cls,
        "units_of_tiles",
        lambda self, tiles: original(self, [t for t in tiles if t in keep]),
    )
    tiles, units = seed.pick(p)
    assert set(tiles) == keep and len(units) == p.k["batch_size"] == len(set(units))
    assert set(p.pipeline.dataset.tile_of(units)) == keep


def test_despeckle_3x3_flips_only_fully_isolated_units():
    g = np.zeros((6, 6), dtype=np.int16)
    g[:, 3:] = 1  # a straight border between two classes
    g[1, 1] = 2  # a loner: flips to the neighbours' class
    g[3, 4] = g[4, 4] = 2  # a pair: each has one neighbour of its class, both stay
    g[0, 5] = 3  # a corner loner: its three real neighbours decide
    out = despeckle_3x3(g.reshape(-1), 6).reshape(6, 6)
    assert out[1, 1] == 0 and out[0, 5] == 1 and out[3, 4] == out[4, 4] == 2
    assert (out[:, :3] == 0).all() and (out[1:, 3:][out[1:, 3:] != 2] == 1).all()
    minority = np.array([[0, 0, 0], [1, 2, 1], [1, 1, 0]], dtype=np.int16)  # outvoted, not alone
    minority[1, 0] = 2  # one neighbour shares the class
    assert despeckle_3x3(minority.reshape(-1), 3).reshape(3, 3)[1, 1] == 2
    minority[1, 0] = 1  # now truly alone: 4 ones vs 4 zeros, argmax takes the lower class
    assert despeckle_3x3(minority.reshape(-1), 3).reshape(3, 3)[1, 1] == 0


def test_cross_validate_degenerate_and_regular():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 3))
    y = np.array([0, 0, 0, 1, 1, 1])
    cv, oof = cross_validate(Forest(n_estimators=10), X, y, np.zeros(6, int), k=3)
    assert cv["degenerate"] and cv["f1"] is None and oof.shape == (6, 3)
    X = np.concatenate([rng.normal(0, 1, (40, 3)), rng.normal(4, 1, (40, 3))])
    y = np.repeat([0, 1], 40)
    groups = np.tile(np.arange(8), 10)
    cv, oof = cross_validate(Forest(n_estimators=20), X, y, groups, k=2)
    assert not cv["degenerate"] and cv["n_splits"] == 5 and cv["f1"] > 0.9
    frame = pd.DataFrame(
        {"unit": np.arange(80), "label": y, "predicted": oof.argmax(1), "confidence": oof.max(1)}
    )
    m = mistakes(frame)
    assert list(m.columns) == ["unit", "label", "predicted", "confidence"]
    assert (m["predicted"] != m["label"]).all()


def test_cv_folds_hold_out_whole_tiles(synthetic_project):
    p = synthetic_project
    ds, rng = p.pipeline.dataset, np.random.default_rng(0)
    tiles = ["r0c0", "r1c2", "r2c1", "r3c3"]
    units = np.concatenate([rng.choice(ds.units_of_tiles([t]), 10, replace=False) for t in tiles])
    y = np.tile(np.arange(4), 10)  # every class in every tile
    groups = ds.tile_index(units)
    assert len(set(groups)) == 4 and all(len(set(groups[i : i + 10])) == 1 for i in (0, 10, 20))
    X = np.asarray(p.features()[units], dtype=np.float32)
    cv, oof = cross_validate(Forest(n_estimators=20), X, y, groups, 4)
    assert cv["n_splits"] == 4 and not cv["degenerate"] and np.isfinite(oof).all()
    one = ds.tile_index(units[:10])  # one tile: it trains and scores on the same labels
    cv, _ = cross_validate(Forest(n_estimators=20), X[:10], y[:10], one, 4)
    assert cv["degenerate"] and cv["f1"] is None and cv["reason"].endswith("1 tiles")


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
    write_history(p, [(0.5, 0.5, 3), (0.6, 0.4, 4), (0.7, 0.3, 5)])
    assert not stop_check(p)["stop"]
    write_history(p, [(0.5, 0.5, 3), (0.7, 0.3, 5), (0.705, 0.3, 5), (0.701, 0.302, 6)])
    out = stop_check(p)
    assert not out["stop"] and "judge" in out["reason"]
    write_history(p, [(0.5, 0.5, 3), (0.7, 0.3, 5), (0.705, 0.3, 5), (0.701, 0.302, 5)])
    assert stop_check(p)["stop"]
    write_history(p, [(0.5, 0.5, 3), (0.6, 0.4, 4), (0.7, 0.3, 9), (0.8, 0.2, 10)])
    assert not stop_check(p)["stop"]  # one 10 is not enough
    write_history(p, [(0.5, 0.5, 3), (0.6, 0.4, 4), (0.7, 0.3, 10), (0.8, 0.2, 10)])
    out = stop_check(p)
    assert out["stop"] and "10 twice" in out["reason"]
    p.meta["constants"]["n_max"] = 2
    assert "label budget" in stop_check(p)["reason"]


def test_confidence_factor_and_weighted_fit():
    from dira.stop import _flat
    from dira.train import confidence_factor, fit_model

    table = {"high": 1.0, "medium": 0.6, "low": 0.3}
    w = confidence_factor(pd.Series(["high", None, "low", "weird", float("nan")]), table)
    assert np.allclose(w, [1.0, 0.6, 0.3, 0.6, 0.6])
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (20, 3)), rng.normal(4, 1, (20, 3))])
    y = np.repeat([0, 1], 20)
    m = fit_model(Forest(n_estimators=10), X, y, 2, np.full(40, 0.5, np.float32))
    assert m.predict_proba(X).shape == (40, 2)
    assert not _flat([0.5, 0.5, 0.5], 0.0)
