# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sampler contract: `pick(ctx, n)` returns places best first and DIRA keeps the first `n`
it can use; samplers run in order to fill one batch, each task naming its sampler; before any map
`first(ctx, n)` picks the first batch."""

import numpy as np
import pandas as pd
import pytest

from dira import loop, sample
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
    assert [p.location for _, p in out] == [0, 2, 3]  # labeled 0 is fine, queued 1 is not

    class Twice(Sampler):  # a repeat and a unit outside the pool are skipped, not fatal
        def pick(self, ctx, n):
            return [Pick(2), Pick(2), Pick(50), Pick(3)]

    assert [p.location for _, p in fill([Twice()], ctx, np.arange(10), 5)] == [2, 3]

    class Again(Sampler):  # a labeled unit is a unit like any other
        def pick(self, ctx, n):
            return [Pick(0, hint="look again"), Pick(path="2/4"), Pick(0)]

    out = fill([Again()], ctx, np.arange(10), 5)
    assert [(p.location, p.path, p.hint) for _, p in out] == [
        (0, "", "look again"),
        (None, "2/4", ""),
    ]


def test_fill_checks_region_paths():
    class Areas(Sampler):
        def pick(self, ctx, n):
            return [Pick(path="2/9")]

    with pytest.raises(ValueError):
        fill([Areas()], _ctx(), np.arange(10), 5)


def test_labels_only_picks_skip_candidate_enumeration(synthetic_project, monkeypatch):
    p = synthetic_project
    ds = p.pipeline.dataset
    p.pipeline.encoder = p.pipeline.trainer = None
    ds.valid = np.ones(ds.n_units, dtype=bool)
    ds.valid[2] = False
    fabricate(p, n_mistakes=0, units=[0])
    m = p.memory()
    m.add("label", "", "Asker", 0, unit=1)
    seen = []
    valid_at = ds.valid_at

    def checked(units):
        seen.extend(units)
        return valid_at(units)

    def enumerate_candidates():
        raise AssertionError("labels-only picks do not need a candidate array")

    class Mixed(Sampler):
        def pick(self, ctx, n):
            return [Pick(u) for u in [0, 1, 2, -1, ds.n_units, 3, 3, 4]] + [Pick(path="2")]

        first = pick

    p.pipeline.samplers = [Mixed()]
    monkeypatch.setattr(p, "candidates", enumerate_candidates)
    monkeypatch.setattr(ds, "valid_at", checked)
    picks = sample.batch(p, sample.context(p, mapped=False))
    want = [(0, ""), (3, ""), (4, ""), (None, "2")]  # labeled 0 may be relabeled; 1 is queued
    assert [(pick.location, pick.path) for _, pick in picks] == want
    assert seen == [0, 2, 3, 4]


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
        return [Pick(path="2", hint="find water") for _ in range(2)]


def test_samplers_run_in_order_and_their_picks_fill_one_batch(synthetic_project):
    p = synthetic_project
    p.pipeline.samplers = [Regions(), Disputed(), Ranked()]
    fabricate(p, n_mistakes=5)
    batch = p.k["batch_size"]
    res = sample.sample(p)
    tasks = res["tasks"]
    assert list(tasks) == ["Regions", "Disputed", "Ranked"]
    assert res["n_region"] == len(tasks["Regions"]) == 2
    assert res["n_relabel"] == len(tasks["Disputed"]) == 5  # the map disagrees with 5 labels
    assert len(tasks["Ranked"]) == batch - 2 - 5 == len(res["new_sites"])
    st = Memory(p.root).state()
    rec = st[tasks["Regions"][0]]
    assert rec.kind == "label" and rec.creator == "Regions" and rec.unit is None
    assert rec.path == "2" and rec.meta == {"hint": "find water"} and rec.iteration == 1
    again = [st[i] for i in tasks["Disputed"]]
    assert {r.creator for r in again} == {"Disputed"} and all(r.meta["hint"] for r in again)
    assert {st[i].kind for i in [*tasks["Ranked"], *tasks["Disputed"]]} == {"label"}


class Listed(Sampler):
    """A fixed site list: the first batch and every later one, until each site has a label."""

    def __init__(self, units):
        self.units = units

    def pick(self, ctx, n):
        done = set(ctx.labels["unit"].tolist()) if len(ctx.labels) else set()
        return [Pick(u) for u in self.units if u not in done]

    first = pick


def test_the_first_batch_is_random_by_default_or_the_samplers_own(synthetic_project):
    p = synthetic_project
    batch = int(p.k["batch_size"])
    out = sample.first(p)
    valid = set(p.pipeline.dataset.valid_units.tolist())
    assert len(out["sites"]) == batch == len(set(out["sites"])) and set(out["sites"]) <= valid
    assert list(out["tasks"]) == ["Asker"]  # the first sampler fills it alone
    assert not set(sample.first(p)["sites"]) & set(out["sites"])  # queued units are not repicked


def test_a_sampler_with_its_own_first_batch_fills_it_then_the_rest(synthetic_project):
    p = synthetic_project
    batch = int(p.k["batch_size"])
    sites = [int(u) for u in p.pipeline.dataset.valid_units[::7][: batch + 3]]
    p.pipeline.samplers = [Listed(sites)]
    out = sample.first(p)
    st = Memory(p.root).state()
    first = [st[i] for i in out["tasks"]["Listed"]]
    assert out["sites"] == sites[:batch]
    assert [x.unit for x in first] == sites[:batch] and {x.creator for x in first} == {"Listed"}
    fabricate(p, n_mistakes=0, units=sites[:batch])
    for x in first:  # labeled: no longer queued
        m = Memory(p.root)
        m.claim(x.id, "j0")
        m.done(x.id, "j0", "label: water (high).")
    res = sample.sample(p)
    assert res["new_sites"] == sites[batch:] and list(res["tasks"]) == ["Listed"]


def test_a_stopping_iteration_asks_no_sampler(synthetic_project, monkeypatch):
    class Costly(Sampler):
        def pick(self, ctx, n):
            raise AssertionError("asked on a stopping iteration")

    p = synthetic_project
    p.pipeline.samplers = [Costly()]
    fabricate(p, n_mistakes=0)
    p.meta["constants"]["n_max"] = 1  # the label cap is reached
    monkeypatch.setattr(loop, "label", lambda project: {})
    out = loop.iterate(p)
    assert out["stop"]["stop"] and "label budget" in out["stop"]["reason"]
    assert "sample" not in out and (p.it_dir(0) / "stop.json").exists()


def test_a_run_stops_only_once_its_samplers_return_no_pick(synthetic_project, monkeypatch):
    class Scripted(Sampler):
        def __init__(self, rounds):
            self.rounds = rounds

        def pick(self, ctx, n):
            return self.rounds.pop(0)

        first = pick  # the run makes no map

    p = synthetic_project
    off = len(p.pipeline.dataset.valid_units) + 5  # off the grid: DIRA drops it
    p.pipeline.encoder = p.pipeline.trainer = None
    p.pipeline.samplers = [Scripted([[Pick(3)], [], [Pick(off)], []])]
    monkeypatch.setattr(loop, "label", lambda project: {})  # tasks stay open until done here
    first = loop.iterate(p)
    assert not first["stop"]["stop"] and not first["sample"]["returned"]["Scripted"]  # 3 is open
    m = Memory(p.root)
    task = m.tasks("open")[0]
    m.claim(task.id, "j0")
    m.done(task.id, "j0", "label: water (high).")
    dropped = loop.iterate(p)  # a pick DIRA cannot use keeps the run going
    assert not dropped["stop"]["stop"] and not dropped["sample"]["tasks"]
    out = loop.iterate(p)
    assert out["stop"]["stop"] and "returned no pick" in out["stop"]["reason"]
    assert (p.it_dir(2) / "stop.json").exists() and not p.pipeline.samplers[0].rounds
