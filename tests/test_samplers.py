# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sampler contract: `pick(ctx, n)` returns places best first and DIRA keeps the first `n`
it can use; samplers run in order to fill one batch, each task naming its sampler; a sampler
written for the old signature fails with the fix."""

import numpy as np
import pandas as pd
import pytest

from dira import sample
from dira.memory import Memory
from dira.project import LABEL_COLUMNS
from dira.samplers import Pick, SampleContext, Sampler, fill
from tests.fixtures.parts import Disputed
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


class Ranked(Sampler):
    def pick(self, ctx, n):
        return [Pick(int(u)) for u in range(len(ctx.features))]  # a full ranking


def test_fill_keeps_the_first_usable_places():
    labels = NO_LABELS.reindex(range(1)).assign(unit=[0])
    ctx = _ctx(labels=labels)
    out = fill([Ranked()], ctx, pool=np.arange(10), n=3, queued={1})
    assert [(name, p.location) for name, p in out] == [("Ranked", 2), ("Ranked", 3), ("Ranked", 4)]

    class Twice(Sampler):  # a repeat and a unit outside the pool are skipped, not fatal
        def pick(self, ctx, n):
            return [Pick(2), Pick(2), Pick(50), Pick(3)]

    assert [p.location for _, p in fill([Twice()], ctx, np.arange(10), 5)] == [2, 3]

    class Review(Sampler):  # a labeled unit only with meta["review"]
        def pick(self, ctx, n):
            return [Pick(0), Pick(0, meta={"review": True})]

    assert [p.meta for _, p in fill([Review()], ctx, np.arange(10), 5)] == [{"review": True}]


def test_fill_checks_areas_and_the_signature():
    class Areas(Sampler):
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
    cand = [u for u in p.pipeline.dataset.valid_units.tolist() if u not in taken]
    assert res["new_sites"] == cand[: p.k["batch_size"]]
    assert list(res["tasks"]) == ["Ranked"]


class Regions(Sampler):
    def pick(self, ctx, n):
        return [Pick(path="2", meta={"hint": "find water"}) for _ in range(2)]


def test_samplers_run_in_order_and_their_picks_fill_one_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [Regions(), Disputed(), Ranked()]
    fabricate(p, n_mistakes=5)
    batch, cap = p.k["batch_size"], round(p.k["similarity_uncertainty_split"] * p.k["batch_size"])
    res = sample.sample(p)
    tasks = res["tasks"]
    assert list(tasks) == ["Regions", "Disputed", "Ranked"]
    assert res["n_explore"] == len(tasks["Regions"]) == 2
    assert res["n_reviews"] == len(tasks["Disputed"]) == min(5, cap)
    assert len(tasks["Ranked"]) == batch - 2 - min(5, cap) == len(res["new_sites"])
    st = Memory(p.root).state()
    rec = st[tasks["Regions"][0]]
    assert rec.kind == "explore" and rec.creator == "Regions" and rec.unit is None
    assert rec.path == "2" and rec.text == "find water" and rec.iteration == 1
    reviews = [st[i] for i in tasks["Disputed"]]
    assert {r.kind for r in reviews} == {"review"} and {r.creator for r in reviews} == {"Disputed"}
    assert all(r.meta["label"] in p.pipeline.classes and "review" not in r.meta for r in reviews)
    assert {st[i].kind for i in tasks["Ranked"]} == {"label"}


class Listed(Sampler):
    """A fixed site list: the first batch and every later one, until each site has a label."""

    seeds = True

    def __init__(self, units):
        self.units = units

    def pick(self, ctx, n):
        done = set(ctx.labels["unit"].tolist()) if len(ctx.labels) else set()
        return [Pick(u) for u in self.units if u not in done]


def test_a_seeding_sampler_fills_the_first_batch_then_the_rest(synthetic_project):
    from dira import label

    p = synthetic_project
    batch = int(p.k["batch_size"])
    sites = [int(u) for u in p.pipeline.dataset.valid_units[::7][: batch + 3]]
    p.pipeline.samplers = [Listed(sites)]
    out = label.seed(p)
    st = Memory(p.root).state()
    first = [st[i] for i in out["tasks"]]
    assert out["sites"] == sites[:batch] and out["tiles"] == []
    assert [x.unit for x in first] == sites[:batch] and {x.creator for x in first} == {"Listed"}
    fabricate(p, n_mistakes=0, units=sites[:batch])
    res = sample.sample(p)
    assert res["new_sites"] == sites[batch:] and list(res["tasks"]) == ["Listed"]
