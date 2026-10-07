# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sampler contract: `pick(ctx, n)` returns places best first and DIRA keeps the first `n`
it can use; the built-ins pick the least certain units, the model's disputed labels for review
and the judge's areas; samplers run in order to fill one batch, each task naming its sampler;
a sampler written for the old signature fails with the fix."""

import numpy as np
import pandas as pd
import pytest

from dira import Pipeline, sample
from dira.memory import Memory
from dira.project import LABEL_COLUMNS
from dira.samplers import Pick, SampleContext, UncertaintySampler, fill
from dira.samplers.diversity import DiversitySampler
from dira.samplers.judge import JudgeSampler
from dira.samplers.mistake import MistakeSampler
from dira.train import mistakes
from tests.fixtures.synthetic_project import fabricate

NO_LABELS = pd.DataFrame(columns=LABEL_COLUMNS)


def _ctx(n=20, k=2, features=None, seed=0, mapped=None, labels=NO_LABELS):
    """Unit u is of class u % k; uncertainty grows with u. `mapped` limits the mapped units."""
    unc = np.linspace(0.0, 1.0, n) / 2.5  # under 1/2: the class keeps the top probability
    probs = np.repeat((unc / (k - 1))[:, None], k, axis=1)
    probs[np.arange(n), np.arange(n) % k] = 1 - unc
    if mapped is not None:
        off = np.ones(n, dtype=bool)
        off[list(mapped)] = False
        probs[off] = np.nan
    return SampleContext(
        predicted_probs=probs,
        features=np.zeros((n, 3), np.float32) if features is None else features,
        rng=np.random.default_rng(seed),
        labels=labels,
    )


def _units(picks):
    return [p.location for p in picks]


def test_uncertainty_sampler_takes_the_least_certain_per_class_then_spares():
    picks = UncertaintySampler().pick(_ctx(), 4)
    assert sorted(_units(picks)[:4]) == [16, 17, 18, 19]  # the two most uncertain of each class
    assert sorted(_units(picks)[4:]) == [12, 13, 14, 15]  # then as many spares, the same way


class Ranked:
    def pick(self, ctx, n):
        return [Pick(int(u)) for u in range(len(ctx.features))]  # a full ranking


def test_fill_keeps_the_first_usable_places():
    labels = NO_LABELS.reindex(range(1)).assign(unit=[0])
    ctx = _ctx(labels=labels)
    out = fill([Ranked()], ctx, pool=np.arange(10), n=3, queued={1})
    assert [(name, p.location) for name, p in out] == [("Ranked", 2), ("Ranked", 3), ("Ranked", 4)]

    class Twice:  # a repeat and a unit outside the pool are skipped, not fatal
        def pick(self, ctx, n):
            return [Pick(2), Pick(2), Pick(50), Pick(3)]

    assert [p.location for _, p in fill([Twice()], ctx, np.arange(10), 5)] == [2, 3]

    class Review:  # a labeled unit only with meta["review"]
        def pick(self, ctx, n):
            return [Pick(0), Pick(0, meta={"review": True})]

    assert [p.meta for _, p in fill([Review()], ctx, np.arange(10), 5)] == [{"review": True}]


def test_fill_checks_areas_and_the_signature():
    class Areas:
        def pick(self, ctx, n):
            return [Pick(path="2/4", meta={"hint": "find water"}), Pick(path="2")]

    with pytest.raises(ValueError, match="without a hint"):
        fill([Areas()], _ctx(), np.arange(10), 5)

    class Old:
        def pick(self, ctx, candidates, n):
            return []

    with pytest.raises(TypeError, match=r"old signature.*pick\(ctx, n\)"):
        fill([Old()], _ctx(), np.arange(10), 5)


def test_a_custom_sampler_fills_the_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [Ranked()]  # the cached pipeline object the loop reads
    fabricate(p, n_mistakes=0)
    res = sample.sample(p)
    taken = set(p.labels()["unit"].tolist())
    cand = [u for u in p.pipeline.units_in(p.pipeline.block_ids).tolist() if u not in taken]
    assert res["new_sites"] == cand[: p.k["batch_size"]]
    assert list(res["tasks"]) == ["Ranked"]


def _blobs(n_per=100, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], dtype=np.float32)
    X = np.concatenate([c + rng.normal(0, 0.5, (n_per, 3)) for c in centres]).astype(np.float32)
    return X, centres, np.repeat(np.arange(3), n_per)


def test_diversity_sampler_covers_every_blob():
    X, centres, blob = _blobs()
    picks = np.array(_units(DiversitySampler().pick(_ctx(len(X), features=X), 3)[:3]))
    assert len(picks) == 3 and set(blob[picks]) == {0, 1, 2}
    assert (np.linalg.norm(X[picks] - centres[blob[picks]], axis=1) < 1.5).all()


def test_diversity_sampler_handles_nan_rows_and_tiny_pools():
    X, _, _ = _blobs(n_per=10)
    X[::2] = np.nan  # valid units may still lack imagery
    picks = _units(DiversitySampler().pick(_ctx(len(X), features=X), 6))[:6]
    assert len(set(picks)) == 6 and not (np.asarray(picks) % 2 == 0).any()
    tiny = _ctx(len(X), features=X, mapped=[1, 3, 5])
    assert sorted(_units(DiversitySampler().pick(tiny, 3))) == [1, 3, 5]


def test_diversity_sampler_is_deterministic():
    X, _, _ = _blobs()
    a = DiversitySampler().pick(_ctx(len(X), features=X, seed=7), 5)
    b = DiversitySampler().pick(_ctx(len(X), features=X, seed=7), 5)
    assert a == b and len(a) >= 5


def test_diversity_sampler_fills_a_spaced_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [DiversitySampler()]
    fabricate(p, n_mistakes=0)
    picks = sample.sample(p)["new_sites"]
    taken = set(p.labels()["unit"].tolist())
    assert len(picks) == p.k["batch_size"] and len(set(picks)) == len(picks)
    assert taken.isdisjoint(picks)
    xy = p.pipeline.unit_xy[picks]
    gaps = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))[~np.eye(len(picks), dtype=bool)]
    assert (gaps >= p.k["min_sep_m"]).all()


class Regions:
    def pick(self, ctx, n):
        return [Pick(path="2", meta={"hint": "find water"}) for _ in range(2)]


def test_samplers_run_in_order_and_their_picks_fill_one_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [Regions(), MistakeSampler(), Ranked()]
    fabricate(p, n_mistakes=5)
    batch, cap = p.k["batch_size"], round(p.k["similarity_uncertainty_split"] * p.k["batch_size"])
    res = sample.sample(p)
    tasks = res["tasks"]
    assert list(tasks) == ["Regions", "MistakeSampler", "Ranked"]
    assert res["n_explore"] == len(tasks["Regions"]) == 2
    assert res["n_reviews"] == len(tasks["MistakeSampler"]) == min(5, cap)
    assert len(tasks["Ranked"]) == batch - 2 - min(5, cap) == len(res["new_sites"])
    st = Memory(p.root).state()
    rec = st[tasks["Regions"][0]]
    assert rec.kind == "explore" and rec.creator == "Regions" and rec.unit is None
    assert rec.path == "2" and rec.text == "find water" and rec.iteration == 1
    reviews = [st[i] for i in tasks["MistakeSampler"]]
    assert {r.kind for r in reviews} == {"review"} and {r.creator for r in reviews} == {
        "MistakeSampler"
    }
    assert all(r.meta["label"] in p.pipeline.classes and "review" not in r.meta for r in reviews)
    assert {st[i].kind for i in tasks["Ranked"]} == {"label"}


def test_mistake_sampler_matches_the_oof_disagreements(synthetic_project):
    p = synthetic_project
    fabricate(p, n_mistakes=5)
    ctx = sample.context(p)
    cap = round(p.k["similarity_uncertainty_split"] * p.k["batch_size"])
    picks = MistakeSampler().pick(ctx, 99)
    oof = pd.read_parquet(p.it_dir(0) / "oof.parquet")
    want = mistakes(oof).head(cap)
    assert _units(picks) == want["unit"].tolist()
    assert set(picks[0].meta) == {"review", "label", "model", "oof_confidence", "labeler_reason"}
    assert picks[0].meta["oof_confidence"] == round(float(want["confidence"].iloc[0]), 3)
    p.meta["constants"]["ablation"] = p.ablation | {"mistakes": False}
    assert MistakeSampler().pick(sample.context(p), 99) == []
    ctx.project = None
    assert MistakeSampler().pick(ctx, 99) == []
    assert JudgeSampler().pick(ctx, 3) == []


def test_sampler_keyword_replaces_the_last_only(synthetic_project):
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
