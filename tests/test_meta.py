# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records: the fields a posted task carries, before and after a map exists."""

from dira import meta
from dira.core import place
from dira.memory import Memory
from dira.samplers import Pick
from tests.fixtures.synthetic_run import fabricate as _fabricate


def test_posted_tasks_carry_the_site_and_the_pick(synthetic_run):
    p = synthetic_run
    ds = p.pipeline.dataset
    places = [place(*x) for x in p.layout.places([0, 1, 2])]
    _fabricate(p, n_disagreements=2)
    m = Memory(p.root)
    picks = [("DisagreementSampler", Pick(*x, hint="look again")) for x in places]
    ids = meta.post(p, m, picks, 1)
    rec = m.state()[ids[0]]
    assert set(rec.meta) == {"hint"} and rec.at == places[0]  # no map guess, map or not
    assert rec.kind == "label" and rec.creator == "DisagreementSampler" and rec.status == "open"
    assert rec.meta["hint"] == "look again" and rec.iteration == 1  # the iteration that labels it
    assert rec.path == meta.leaf(ds, p.pipeline.unit_m, *places[0]) and rec.path.count("/") == 2
    lon, lat = places[0]
    assert m.line(rec).startswith(f"{ids[0]} · label · lon: {lon:.5f} · lat: {lat:.5f} · path: ")
    again = meta.post(p, m, [("UncertaintySampler", Pick(*places[0]))], 1)
    assert again == ids[:1] and "hint" not in m.state()[ids[0]].meta  # the same place reopens
    assert len(m.state()[ids[0]].history) == 2
    gids = meta.post(p, m, [("JudgeSampler", Pick(view_path="2/4", hint="find water"))], 1)
    (g,) = (m.state()[i] for i in gids)
    assert g.kind == "label" and g.creator == "JudgeSampler" and g.path == "2/4" and g.at is None
    assert g.iteration == 1 and g.meta == {"hint": "find water"}
    assert m.line(g) == f"{g.id} · label · path: 2/4 · hint: find water"
    deep = meta.post(p, m, [("JudgeSampler", Pick(view_path="2/4/4/4/4/1/3"))], 1)
    assert m.state()[deep[0]].path == "2/4/4"  # past the last zoom (3): the leaf that holds it
