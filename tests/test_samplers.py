# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sampler contract: the built-ins pick the least certain units, the model's disputed labels
and the judge's sub-regions; samplers run in order to fill one batch; a custom one fills the
batch; and a sampler that picks outside the candidates fails loudly."""

import numpy as np
import pandas as pd
import pytest

from dira import Pipeline, sample
from dira.memory import Memory
from dira.samplers import Pick, SampleContext, UncertaintySampler, sanitize
from dira.samplers.diversity import DiversitySampler
from dira.samplers.judge import JudgeSampler
from dira.samplers.mistake import MistakeSampler
from dira.train import mistakes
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


def _avail(*units, n=10):
    mask = np.zeros(n, dtype=bool)
    mask[list(units)] = True
    return mask


def test_sanitize_cuts_at_n_and_rejects_strangers_and_repeats():
    picks = sanitize([3, "4", 5, 6], _avail(3, 4, 5), set(), 2)
    assert [p.unit for p in picks] == [3, 4] and picks[0].kind == "uncertain"  # 5, 6 never seen
    assert sanitize([], _avail(1), set(), 3) == []
    with pytest.raises(ValueError, match="not a candidate"):
        sanitize([3, 99], _avail(3, 4), set(), 5)
    with pytest.raises(ValueError, match="already taken"):
        sanitize([3, 3], _avail(3, 4), set(), 5)
    with pytest.raises(ValueError, match="already taken"):  # queued, or an earlier sampler's
        sanitize([Pick("mistake", unit=7)], _avail(3), {7}, 5)


def test_sanitize_accepts_sub_region_picks_with_a_hint():
    region = Pick("explore", path="2/4", hint="find water")
    out = sanitize([region, 3], _avail(3), set(), 5, "random")
    assert out[0] is region and out[1] == Pick("random", unit=3)
    with pytest.raises(ValueError, match="without a hint"):
        sanitize([Pick("explore", path="2")], _avail(3), set(), 5)
    with pytest.raises(ValueError, match="quadrant digits"):
        sanitize([Pick("explore", path="9", hint="x")], _avail(3), set(), 5)


class Ranked:
    def pick(self, ctx, candidates, n):
        return [int(u) for u in candidates]  # a full ranking: the loop keeps the first n


class Stranger:
    def pick(self, ctx, candidates, n):
        return [-1]


def test_a_custom_sampler_fills_the_batch_and_a_broken_one_fails(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [Ranked()]  # the cached pipeline object the loop reads
    fabricate(p, n_mistakes=0)
    res = sample.sample(p)
    taken = set(p.labels()["unit"].tolist())
    cand = [u for u in p.pipeline.units_in(p.pipeline.cell_ids).tolist() if u not in taken]
    assert res["uncertain"] == cand[: p.k["batch_size"]]
    p.meta["iteration"] = 0
    p.pipeline.samplers = [Stranger()]
    with pytest.raises(ValueError, match="not a candidate"):
        sample.sample(p)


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
    p.pipeline.samplers = [DiversitySampler()]
    fabricate(p, n_mistakes=0)
    picks = sample.sample(p)["uncertain"]
    taken = set(p.labels()["unit"].tolist())
    assert len(picks) == p.k["batch_size"] and len(set(picks)) == len(picks)
    assert taken.isdisjoint(picks)
    xy = p.pipeline.unit_xy[picks]
    gaps = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))[~np.eye(len(picks), dtype=bool)]
    assert (gaps >= p.k["min_sep_m"]).all()


class Regions:
    def pick(self, ctx, candidates, n):
        return [Pick("explore", path="2", hint="find water", creator="judge") for _ in range(2)]


def test_samplers_run_in_order_and_their_picks_fill_one_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [Regions(), MistakeSampler(), Ranked()]
    fabricate(p, n_mistakes=5)
    batch, cap = p.k["batch_size"], round(p.k["similarity_uncertainty_split"] * p.k["batch_size"])
    res = sample.sample(p)
    tasks = res["tasks"]
    assert list(tasks) == ["explore", "mistake", "uncertain"]
    assert res["n_explore"] == len(tasks["explore"]) == 2
    assert res["n_mistakes"] == len(tasks["mistake"]) == min(5, cap)
    assert len(tasks["uncertain"]) == batch - 2 - min(5, cap) == len(res["uncertain"])
    st = Memory(p.root).state()
    rec = st[tasks["explore"][0]]
    assert rec.kind == "explore" and rec.creator == "judge" and rec.unit is None
    assert rec.path == "2" and rec.text == "find water" and rec.iteration == 1
    assert {st[i].kind for i in tasks["mistake"]} == {"mistake"}
    assert all(st[i].meta["label"] in p.pipeline.classes for i in tasks["mistake"])


def test_mistake_sampler_matches_the_oof_disagreements(synthetic_project):
    p = synthetic_project
    fabricate(p, n_mistakes=5)
    ctx = sample.context(p)
    cap = round(p.k["similarity_uncertainty_split"] * p.k["batch_size"])
    picks = MistakeSampler().pick(ctx, np.array([], dtype=int), 99)
    oof = pd.read_parquet(p.it_dir(0) / "oof.parquet")
    want = mistakes(oof).head(cap)
    assert [x.unit for x in picks] == want["unit"].tolist()
    assert set(picks[0].meta) == {"label", "model", "oof_confidence", "labeler_reason"}
    assert picks[0].meta["oof_confidence"] == round(float(want["confidence"].iloc[0]), 3)
    p.meta["constants"]["ablation"] = p.ablation | {"mistakes": False}
    assert MistakeSampler().pick(sample.context(p), np.array([], dtype=int), 99) == []
    ctx.project = None
    assert MistakeSampler().pick(ctx, np.array([], dtype=int), 99) == []
    assert JudgeSampler().pick(ctx, np.array([], dtype=int), 3) == []


class Fixed:
    def __init__(self, unit):
        self.unit = unit

    def pick(self, ctx, candidates, n):
        return [Pick("uncertain", unit=self.unit)]  # a Pick skips the candidate check


def test_a_unit_two_samplers_pick_fails_loudly(synthetic_project):
    p = synthetic_project
    labels = fabricate(p, n_mistakes=0)
    free = [u for u in p.pipeline.units_in(p.train_cells).tolist() if u not in set(labels["unit"])]
    p.pipeline.samplers = [Fixed(free[0]), Fixed(free[0])]
    with pytest.raises(ValueError, match="already taken"):
        sample.sample(p)


def test_sampler_keyword_replaces_the_fill_only(synthetic_project):
    from dataclasses import replace

    old = synthetic_project.pipeline
    p = Pipeline(
        name=old.name,
        classes=old.classes,
        datasets=old.datasets,
        encoder=old.encoder,
        trainer=old.trainer,
        sampler=Ranked(),
    )
    assert [type(s).__name__ for s in p.samplers] == ["JudgeSampler", "MistakeSampler", "Ranked"]
    assert [type(s).__name__ for s in replace(p).samplers] == [type(s).__name__ for s in p.samplers]
