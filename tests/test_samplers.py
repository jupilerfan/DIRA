# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sampler contract: the default picks the least certain units, a custom one fills the
batch, and a sampler that picks outside the candidates fails loudly."""

import numpy as np
import pytest

from dira.next import next as next_step
from dira.samplers import SampleContext, UncertaintySampler, sanitize
from dira.samplers.diversity import DiversitySampler
from tests.fixtures.synthetic_project import fabricate


def _ctx(n=20, k=2, features=None, seed=0):
    return SampleContext(
        map_class=np.arange(n) % k,
        uncertainty=np.linspace(0.0, 1.0, n).astype(np.float32),
        features=np.zeros((n, 3), np.float32) if features is None else features,
        unit_xy=None,
        min_sep_m=0.0,
        rng=np.random.default_rng(seed),
    )


def test_uncertainty_sampler_takes_the_least_certain_per_class():
    picks = UncertaintySampler().pick(_ctx(), np.arange(20), 4)
    assert sorted(picks) == [16, 17, 18, 19]  # the two most uncertain of each class


def test_sanitize_cuts_at_n_and_rejects_strangers_and_repeats():
    assert sanitize([3, "4", 5, 6], np.array([3, 4, 5]), 2) == [3, 4]  # 5, 6 never looked at
    assert sanitize([], np.array([1]), 3) == []
    with pytest.raises(ValueError, match="not a candidate"):
        sanitize([3, 99], np.array([3, 4]), 5)
    with pytest.raises(ValueError, match="twice"):
        sanitize([3, 3], np.array([3, 4]), 5)


class Ranked:
    def pick(self, ctx, candidates, n):
        return [int(u) for u in candidates]  # a full ranking: the loop keeps the first n


class Stranger:
    def pick(self, ctx, candidates, n):
        return [-1]


def test_a_custom_sampler_fills_the_batch_and_a_broken_one_fails(synthetic_project):
    p = synthetic_project
    p.pipeline.sampler = Ranked()  # the cached pipeline object the loop reads
    fabricate(p, n_mistakes=0)
    res = next_step(p)
    taken = set(p.labels()["unit"].tolist())
    cand = [u for u in p.pipeline.units_in(p.pipeline.cell_ids).tolist() if u not in taken]
    assert res["uncertain"] == cand[: p.k["batch_size"]]
    p.meta["iteration"] = 0
    p.pipeline.sampler = Stranger()
    with pytest.raises(ValueError, match="not a candidate"):
        next_step(p)


def _blobs(n_per=100, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], dtype=np.float32)
    X = np.concatenate([c + rng.normal(0, 0.5, (n_per, 3)) for c in centres]).astype(np.float32)
    return X, centres, np.repeat(np.arange(3), n_per)


def test_diversity_sampler_covers_every_blob():
    X, centres, blob = _blobs()
    picks = DiversitySampler().pick(_ctx(len(X), features=X), np.arange(len(X)), 3)
    assert len(picks) == 3 and set(blob[picks]) == {0, 1, 2}
    assert (np.linalg.norm(X[picks] - centres[blob[picks]], axis=1) < 1.5).all()


def test_diversity_sampler_handles_nan_rows_and_tiny_pools():
    X, _, _ = _blobs(n_per=10)
    X[::2] = np.nan  # valid units may still lack imagery
    picks = DiversitySampler().pick(_ctx(len(X), features=X), np.arange(len(X)), 6)
    assert len(picks) == 6 and len(set(picks)) == 6 and not (np.asarray(picks) % 2 == 0).any()
    assert sorted(DiversitySampler().pick(_ctx(len(X), features=X), np.array([1, 3, 5]), 3)) == [
        1,
        3,
        5,
    ]


def test_diversity_sampler_is_deterministic():
    X, _, _ = _blobs()
    a = DiversitySampler().pick(_ctx(len(X), features=X, seed=7), np.arange(len(X)), 5)
    b = DiversitySampler().pick(_ctx(len(X), features=X, seed=7), np.arange(len(X)), 5)
    assert a == b and len(a) == 5


def test_diversity_sampler_fills_a_spaced_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.sampler = DiversitySampler()
    fabricate(p, n_mistakes=0)
    picks = next_step(p)["uncertain"]
    taken = set(p.labels()["unit"].tolist())
    assert len(picks) == p.k["batch_size"] and len(set(picks)) == len(picks)
    assert taken.isdisjoint(picks)
    xy = p.pipeline.unit_xy[picks]
    gaps = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))[~np.eye(len(picks), dtype=bool)]
    assert (gaps >= p.k["min_sep_m"]).all()
