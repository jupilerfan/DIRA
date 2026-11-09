# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The train step fits and predicts; map change between iterations drives the stop rule."""

import numpy as np
import pandas as pd

from dira import domain, loop
from dira.project import Project
from dira.stop import stop_check
from dira.train import train
from tests.conftest import make_project_dir
from tests.fixtures.parts import Forest, UnitMeans, make_world
from tests.fixtures.synthetic_project import write_history


def test_map_change_counts_pixels_mapped_in_both_maps(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    n = 10
    old = np.array([0, 0, 1, 1, 2, 2, -1, -1, 0, 1])
    new = np.array([0, 1, 1, 1, 2, 0, 3, -1, -1, 1])
    for d, mc in ((a, old), (b, new)):
        domain.save(d, np.arange(n), mc, np.zeros(n), np.zeros((n, 4)))
    assert domain.changed(a, b) == 2 / 7  # 7 pixels mapped in both, 2 changed class
    assert domain.changed(a, tmp_path / "none") is None
    domain.save(b, np.array([1, 2, 5]), np.array([1, 1, 2]), np.zeros(3), np.zeros((3, 4)))
    assert domain.changed(a, b) == 1 / 3  # fewer windows: only pixels mapped in both count


def test_an_iteration_maps_the_encoders_windows_and_encodes_each_once(tmp_path, monkeypatch):
    big = make_world(tmp_path / "big" / "world.tif", size=640)  # 640 x 640 map pixels: 9 windows
    cfg = make_project_dir(tmp_path / "dira", big, unit_m=2.5)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    enc = p.pipeline.encoder
    assert isinstance(enc, UnitMeans)
    lay = p.layout
    chosen = lay.windows()[:2]  # the top-left two
    monkeypatch.setattr(enc, "windows", lambda t, rng: chosen)
    inside, outside = lay.places([0, 5])[0], lay.places([lay.width * 600 + 600])[0]
    p.write_labels(
        pd.DataFrame(
            {
                "lon": [inside[0], lay.places([5])[0][0], outside[0]],
                "lat": [inside[1], lay.places([5])[0][1], outside[1]],
                "label": [0, 1, 1],
                "confidence": "high",
                "reason": "",
                "iteration": 0,
                "dropped": False,
                "job": ["a", "b", "c"],
            }
        )
    )
    out = train(p)
    assert out["windows"] == 2 and out["pixels"] == 2 * 256 * 256 and out["n_labels"] == 3
    rows, cols = np.divmod(p.current_map(0).pixels, lay.width)
    assert rows.max() < 256 and cols.max() < 512  # nothing outside the two windows
    assert enc.calls == [*chosen, (600, 600, 1, 1)]  # the label off the windows: one pixel
    assert len(list((p.root / "features").glob("*.npy"))) == 2
    p.meta["iteration"] = 1
    train(p)  # the kept features: nothing is encoded again
    assert len(enc.calls) == 3 and domain.changed(p.it_dir(0), p.it_dir(1)) == 0.0


def test_training_holds_one_windows_features_at_a_time(tmp_path, monkeypatch):
    import weakref

    big = make_world(tmp_path / "big" / "world.tif", size=640)  # 9 windows
    cfg = make_project_dir(tmp_path / "dira", big, unit_m=2.5)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    lay = p.layout
    a, b = lay.places([0])[0], lay.places([lay.width * 600 + 600])[0]
    p.write_labels(_labels([a, b], [0, 1]))
    live: list = []
    most = [0]
    real = domain.window_features

    def counted(root, encoder, window):
        px, F = real(root, encoder, window)
        live[:] = [r for r in live if r() is not None]
        live.append(weakref.ref(F))
        most[0] = max(most[0], len(live))
        return px, F

    monkeypatch.setattr(domain, "window_features", counted)
    out = train(p)
    assert out["windows"] == 9 and out["pixels"] == 640 * 640
    assert most[0] <= 2  # the window being read, and at most the one before it


def test_labels_without_features_give_an_empty_map(synthetic_project):
    p = synthetic_project
    p.write_labels(_labels([(0.0, 0.0), (1.0, 1.0)], [0, 1]))  # far off the region
    out = train(p)
    assert out["n_labels"] == 0 and len(p.current_map(0)) == 0


def _labels(places, labels) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lon": [float(x[0]) for x in places],
            "lat": [float(x[1]) for x in places],
            "label": labels,
            "confidence": "high",
            "reason": "",
            "iteration": 0,
            "dropped": False,
            "job": [f"j{i}" for i in range(len(places))],
        }
    )


def test_stop_rule(synthetic_project):
    p = synthetic_project
    p.meta["constants"]["max_iters"] = 10  # the fixture's 3 would fire first
    p.write_labels(
        pd.DataFrame(
            {
                "lon": [1.0, 2.0],
                "lat": [0.0, 0.0],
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
