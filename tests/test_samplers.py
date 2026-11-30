# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import pytest
from shapely.geometry import box as rectangle

from dira import labels as lab
from dira import loop, sample
from dira.label import picks_of
from dira.layout import inside
from dira.samplers import VIEW_UNITS, Pick, Sampler, random_picks
from tests.fixtures.parts import Disputed, lonlat_of
from tests.fixtures.synthetic_run import fabricate


class Ranked(Sampler):
    def pick(self, ctx, n):
        return [Pick(*x) for x in ctx.places]


def test_samplers_run_in_order_and_their_usable_picks_fill_one_batch(synthetic_run):
    p = synthetic_run
    lon, lat = lonlat_of(p.pipeline.region, 0.75, 0.25)

    class Regions(Sampler):
        def pick(self, ctx, n):
            return [Pick(lon, lat, 300.0, "find water"), Pick(lon, lat), Pick(0.0, 0.0)]

    p.pipeline.samplers = [Regions(), Disputed(), Ranked()]
    fabricate(p, n_disagreements=5)
    p.meta["iteration"] = 1
    batch = p.settings["batch_size"]
    out = sample.sample(p)
    assert out["by_sampler"] == {"Regions": 1, "Disputed": 5, "Ranked": batch - 6}
    assert out["returned"]["0:Regions"] == 3 and out["relabel"] == 5
    assert sum(out["by_class"].values()) == batch
    picks = picks_of(p)
    assert len(picks) == batch == len({(x.lon, x.lat) for x in picks})
    site = p.site(lon, lat)
    assert picks[0] == Pick(site[0], site[1], 300.0, "find water")
    assert {x.hint for x in picks[1:6]} == {"The map disagrees with this label."}
    assert {x.buffer for x in picks[1:]} == {VIEW_UNITS * p.pipeline.unit_m / 2}

    class Pairs(Sampler):
        def pick(self, ctx, n):
            return [(lon, lat)]

    p.pipeline.samplers = [Pairs()]
    with pytest.raises(TypeError, match="Pairs.pick returned tuple; return Pick items"):
        sample.sample(p)


def test_a_sampler_sees_no_map_before_the_first_and_every_label_after(synthetic_run):
    seen = []

    class Watch(Sampler):
        def pick(self, ctx, n):
            seen.append(ctx)
            return random_picks(ctx, n)

    p = synthetic_run
    p.pipeline.samplers = [Watch()]
    batch = p.settings["batch_size"]
    sample.sample(p)
    ctx = seen[0]
    assert (ctx.places, ctx.predicted_probs, ctx.features) == (None, None, None)
    assert ctx.labels.empty
    first = picks_of(p)
    assert len(first) == batch and all(inside(p.pipeline.region, x.lon, x.lat) for x in first)
    df = fabricate(p, n_disagreements=0)
    here = df["geometry"][0]
    extra = df.iloc[[0, 0]].assign(iteration=1, job="j1_00", id=["j1_00/d1", "j1_00/d2"])
    extra["geometry"] = [rectangle(*here.buffer(0.0003).bounds), here]
    extra["label"] = [p.pipeline.classes[-1], None]
    extra["note"] = [None, "a note"]
    lab.append(p.root / lab.FILE, extra)
    p.meta["iteration"] = 1
    sample.sample(p)
    ctx = seen[1]
    assert len(ctx.places) == len(ctx.predicted_probs) == len(ctx.features) > 0
    got = ctx.labels
    codes = p.pipeline.codes()
    assert len(got) == len(df) + 1 and list(got["iteration"]) == [0] * len(df) + [1]
    assert list(got["code"]) == [codes[c.lower()] for c in got["label"]]
    poly = got.iloc[-1]
    assert poly["geometry"].geom_type == "Polygon" and poly["code"] == len(codes) - 1
    assert (poly["lon"], poly["lat"]) == pytest.approx((here.x, here.y))
    assert poly["row"] == got["row"][0] >= 0
    assert (got["row"] >= 0).all()
    at = ctx.places[got["row"].to_numpy()]
    assert at == pytest.approx(got[["lon", "lat"]].to_numpy(), abs=1e-6)


def test_a_round_past_the_cap_asks_no_sampler_and_one_without_usable_picks_stops(synthetic_run):
    class Costly(Sampler):
        def pick(self, ctx, n):
            raise AssertionError("asked on a stopping iteration")

    p = synthetic_run
    p.pipeline.samplers = [Costly()]
    p.settings["max_iters"] = 0
    out = loop.iterate(p)
    assert out["stop"]["stop"] and out["stop"]["reason"] == "0 iterations reached"
    assert "sample" not in out and (p.it_dir(0) / "stop.json").exists()

    class Outside(Sampler):
        def pick(self, ctx, n):
            return [Pick(0.0, 0.0)] * n

    p.pipeline.samplers = [Outside()]
    p.settings["max_iters"] = 5
    out = loop.iterate(p)
    assert out["sample"]["returned"] == {"0:Outside": p.settings["batch_size"]}
    assert out["stop"]["reason"] == "the samplers picked nothing" and "label" not in out
    assert picks_of(p) == [] and p.iteration == 0
