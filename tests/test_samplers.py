# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Sampler contract: `pick(ctx, n)` returns places best first and DIRA keeps the first `n`
it can use; samplers run in order to fill one batch, each task naming its sampler; before any map
`pick` gets no predictions."""

import numpy as np
import pandas as pd
import pytest

from dira import Layout, loop, pipelinefile, sample
from dira.core import place
from dira.memory import Memory
from dira.quadtree import inside
from dira.run import LABEL_COLUMNS
from dira.samplers import Pick, SampleContext, Sampler, fill, label_keys, random_picks
from tests.fixtures.parts import Disputed
from tests.fixtures.synthetic_run import fabricate

NO_LABELS = pd.DataFrame(columns=[*LABEL_COLUMNS, "row"])


@pytest.fixture
def ds(project_dir):
    return pipelinefile.load_pipeline(project_dir).dataset


def places_of(ds, pixels, unit_m=10.0) -> np.ndarray:
    """(n, 2) the place keys of map pixels (flat ids of a `unit_m` layout over the world)."""
    lay = Layout.over(ds.crs, ds.bounds, unit_m)
    return np.array([place(*x) for x in lay.places(pixels)])


def _ctx(ds, n=20, k=2, features=None, seed=0, labels=NO_LABELS):
    """Row u is the u-th map pixel of the top row, of class u % k; uncertainty grows with u."""
    unc = np.linspace(0.0, 1.0, n) / 2.5  # under 1/2: the class keeps the top probability
    probs = np.repeat((unc / (k - 1))[:, None], k, axis=1)
    probs[np.arange(n), np.arange(n) % k] = 1 - unc
    return SampleContext(
        dataset=ds,
        unit_m=10.0,
        places=places_of(ds, np.arange(n)),
        predicted_probs=probs,
        features=np.zeros((n, 3), np.float32) if features is None else features,
        rng=np.random.default_rng(seed),
        labels=labels,
    )


def _places(out):
    return [(p.lon, p.lat) for _, p in out]


class Ranked(Sampler):
    def pick(self, ctx, n):
        return [Pick(*x) for x in ctx.places]  # a full ranking


def test_fill_keeps_the_first_usable_places(ds):
    P = [tuple(x) for x in places_of(ds, np.arange(20))]
    labels = NO_LABELS.reindex(range(1)).assign(lon=[P[0][0]], lat=[P[0][1]], row=[0])
    ctx = _ctx(ds, labels=labels)
    out = fill([Ranked()], ctx, n=3, queued={P[1]})
    assert _places(out) == [P[0], P[2], P[3]]  # labeled 0 is fine, queued 1 is not

    class Twice(Sampler):  # a repeat and a place outside the region are skipped, not fatal
        def pick(self, ctx, n):
            return [Pick(*P[2]), Pick(*P[2]), Pick(0.0, 0.0), Pick(*P[3])]

    assert _places(fill([Twice()], ctx, 5)) == [P[2], P[3]]

    class Again(Sampler):  # a labeled place is a place like any other
        def pick(self, ctx, n):
            return [Pick(*P[0], hint="look again"), Pick(view_path="2/4"), Pick(*P[0])]

    out = fill([Again()], ctx, 5)
    assert [(p.lon, p.lat, p.view_path, p.hint) for _, p in out] == [
        (*P[0], "", "look again"),
        (None, None, "2/4", ""),
    ]


def test_fill_checks_region_paths(ds):
    class Areas(Sampler):
        def pick(self, ctx, n):
            return [Pick(view_path="2/9")]

    with pytest.raises(ValueError):
        fill([Areas()], _ctx(ds), 5)


def test_labels_only_picks_read_imagery_only_at_the_picked_places(synthetic_run, monkeypatch):
    p = synthetic_run
    ds = p.pipeline.dataset
    P = [tuple(x) for x in places_of(ds, np.arange(6))]
    fabricate(p, n_disagreements=0, places=[P[0]])
    p.pipeline.encoder = p.pipeline.trainer = None
    m = p.memory()
    m.add("label", "", "Asker", 0, at=P[1])
    seen = []

    def has_data(d, lon, lat, unit_m):  # P[2] lies on a hole in the imagery
        seen.append((lon, lat))
        return (lon, lat) != P[2]

    class Mixed(Sampler):
        def pick(self, ctx, n):
            out = [Pick(*P[u]) for u in (0, 1, 2)] + [Pick(0.0, 0.0)]
            return out + [Pick(*P[u]) for u in (3, 3, 4)] + [Pick(view_path="2")]

    p.pipeline.samplers = [Mixed()]
    monkeypatch.setattr("dira.samplers.has_data", has_data)
    picks = sample.batch(p, sample.context(p, mapped=False))
    want = [(*P[0], ""), (*P[3], ""), (*P[4], ""), (None, None, "2")]  # 0 relabeled; 1 queued
    assert [(x.lon, x.lat, x.view_path) for _, x in picks] == want
    assert seen == [P[0], P[2], P[3], P[4]]  # one read per new place, none up front


def test_a_custom_sampler_fills_the_batch(synthetic_run):
    p = synthetic_run
    p.pipeline.samplers = [Ranked()]  # the cached pipeline object the loop reads
    fabricate(p, n_disagreements=0)
    res = sample.sample(p)
    taken = {place(a, b) for a, b in zip(p.labels()["lon"], p.labels()["lat"])}
    mapped = [place(*x) for x in p.current_map(0).places]  # every pixel, in row order
    cand = [list(x) for x in mapped if x not in taken]
    assert res["new_sites"] == cand[: p.settings["batch_size"]]
    assert list(res["tasks"]) == ["Ranked"]


class Regions(Sampler):
    def pick(self, ctx, n):
        return [Pick(view_path="2", hint="find water") for _ in range(2)]


def test_samplers_run_in_order_and_their_picks_fill_one_batch(synthetic_run):
    p = synthetic_run
    p.pipeline.samplers = [Regions(), Disputed(), Ranked()]
    fabricate(p, n_disagreements=5)
    batch = p.settings["batch_size"]
    res = sample.sample(p)
    tasks = res["tasks"]
    assert list(tasks) == ["Regions", "Disputed", "Ranked"]
    assert res["n_region"] == len(tasks["Regions"]) == 2
    assert res["n_relabel"] == len(tasks["Disputed"]) == 5  # the map disagrees with 5 labels
    assert len(tasks["Ranked"]) == batch - 2 - 5 == len(res["new_sites"])
    st = Memory(p.root).state()
    rec = st[tasks["Regions"][0]]
    assert rec.kind == "label" and rec.creator == "Regions" and rec.at is None
    assert rec.path == "2" and rec.meta == {"hint": "find water"} and rec.iteration == 1
    again = [st[i] for i in tasks["Disputed"]]
    assert {r.creator for r in again} == {"Disputed"} and all(r.meta["hint"] for r in again)
    assert {st[i].kind for i in [*tasks["Ranked"], *tasks["Disputed"]]} == {"label"}


class Listed(Sampler):
    """A fixed site list: the first batch and every later one, until each site has a label."""

    def __init__(self, places):
        self.places = places

    def pick(self, ctx, n):
        done = label_keys(ctx.labels)
        return [Pick(*x) for x in self.places if x not in done]


def test_the_first_batch_is_picked_without_predictions(synthetic_run):
    seen = []

    class Watch(Sampler):
        def pick(self, ctx, n):
            seen.append((ctx.places, ctx.predicted_probs, ctx.features))
            return []

    p = synthetic_run
    p.pipeline.samplers = [Watch(), *p.pipeline.samplers]
    sample.first(p)
    assert seen == [(None, None, None)]


def test_the_first_batch_comes_from_the_samplers_that_pick_without_a_map(synthetic_run):
    p = synthetic_run
    batch = int(p.settings["batch_size"])
    out = sample.first(p)
    sites = {tuple(x) for x in out["sites"]}
    ds = p.pipeline.dataset
    assert len(out["sites"]) == batch == len(sites) and all(inside(ds, *x) for x in sites)
    assert list(out["tasks"]) == ["LeastSure"]  # Asker and Disputed need a map: random_picks
    again = {tuple(x) for x in sample.first(p)["sites"]}
    assert not again & sites  # queued places are not repicked


def test_a_sampler_with_its_own_first_batch_fills_it_then_the_rest(synthetic_run):
    p = synthetic_run
    batch = int(p.settings["batch_size"])
    sites = [tuple(x) for x in places_of(p.pipeline.dataset, np.arange(0, 7 * (batch + 3), 7))]
    p.pipeline.samplers = [Listed(sites)]
    out = sample.first(p)
    st = Memory(p.root).state()
    first = [st[i] for i in out["tasks"]["Listed"]]
    assert out["sites"] == [list(x) for x in sites[:batch]]
    assert [x.at for x in first] == sites[:batch] and {x.creator for x in first} == {"Listed"}
    fabricate(p, n_disagreements=0, places=sites[:batch])
    for x in first:  # labeled: no longer queued
        m = Memory(p.root)
        m.claim(x.id, "j0")
        m.done(x.id, "j0", "label: water (high).")
    res = sample.sample(p)
    assert res["new_sites"] == [list(x) for x in sites[batch:]]
    assert list(res["tasks"]) == ["Listed"]


def test_a_stopping_iteration_asks_no_sampler(synthetic_run, monkeypatch):
    class Costly(Sampler):
        def pick(self, ctx, n):
            if ctx.predicted_probs is None:  # the first batch, before the iteration under test
                return random_picks(ctx, n)
            raise AssertionError("asked on a stopping iteration")

    p = synthetic_run
    p.pipeline.samplers = [Costly()]
    fabricate(p, n_disagreements=0)
    p.settings["n_max"] = 1  # the label cap is reached
    monkeypatch.setattr(loop, "label", lambda run: {})
    out = loop.iterate(p)
    assert out["stop"]["stop"] and "label budget" in out["stop"]["reason"]
    assert "sample" not in out and (p.it_dir(0) / "stop.json").exists()


def test_a_run_stops_only_once_its_samplers_return_no_pick(synthetic_run, monkeypatch):
    class Scripted(Sampler):
        def __init__(self, rounds):
            self.rounds = rounds

        def pick(self, ctx, n):
            return self.rounds.pop(0)

    p = synthetic_run
    here = tuple(places_of(p.pipeline.dataset, [3])[0])
    off = Pick(0.0, 0.0)  # outside the region: DIRA drops it
    p.pipeline.encoder = p.pipeline.trainer = None
    p.pipeline.samplers = [Scripted([[Pick(*here)], [], [off], []])]
    monkeypatch.setattr(loop, "label", lambda run: {})  # tasks stay open until done here
    first = loop.iterate(p)
    assert not first["stop"]["stop"] and not first["sample"]["returned"]["Scripted"]  # it's open
    m = Memory(p.root)
    task = m.tasks("open")[0]
    m.claim(task.id, "j0")
    m.done(task.id, "j0", "label: water (high).")
    dropped = loop.iterate(p)  # a pick DIRA cannot use keeps the run going
    assert not dropped["stop"]["stop"] and not dropped["sample"]["tasks"]
    out = loop.iterate(p)
    assert out["stop"]["stop"] and "returned no pick" in out["stop"]["reason"]
    assert (p.it_dir(2) / "stop.json").exists() and not p.pipeline.samplers[0].rounds
