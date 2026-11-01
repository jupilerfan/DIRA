# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records: the fields a posted task carries, before and after a map exists."""

from dira import meta
from dira.memory import Memory
from dira.samplers import Pick
from tests.fixtures.synthetic_project import fabricate as _fabricate


def test_posted_tasks_carry_the_site_and_the_pick(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    units = [int(u) for u in pipeline.dataset.valid_units[:3]]
    _fabricate(p, n_mistakes=2)
    m = Memory(p.root)
    picks = [("MistakeSampler", Pick(u, hint="look again")) for u in units]
    ids = meta.post(p, m, picks, 1)
    rec = m.state()[ids[0]]
    assert set(rec.meta) == {"tile", "lat", "lon", "hint"}  # no map guess, map or not
    assert rec.meta["tile"] == pipeline.dataset.tile_of(units[:1])[0] == "r0c0"
    assert rec.kind == "label" and rec.creator == "MistakeSampler" and rec.status == "open"
    assert rec.meta["hint"] == "look again" and rec.iteration == 1  # the iteration that labels it
    assert rec.path == meta.leaf(p.pipeline.dataset, int(units[0])) and rec.path.count("/") == 2
    assert m.line(rec).startswith(f"{ids[0]} · label · unit: {int(units[0])} · tile: r0c0")
    again = meta.post(p, m, [("UncertaintySampler", Pick(units[0]))], 1)
    assert again == ids[:1] and "hint" not in m.state()[ids[0]].meta  # the same unit reopens
    assert len(m.state()[ids[0]].history) == 2
    gids = meta.post(p, m, [("JudgeSampler", Pick(path="2/4", hint="find water"))], 1)
    (g,) = (m.state()[i] for i in gids)
    assert g.kind == "label" and g.creator == "JudgeSampler" and g.path == "2/4" and g.unit is None
    assert g.iteration == 1 and g.meta == {"hint": "find water"}
    assert m.line(g) == f"{g.id} · label · path: 2/4 · hint: find water"
    deep = meta.post(p, m, [("JudgeSampler", Pick(path="2/4/4/4/4/1/3"))], 1)
    assert m.state()[deep[0]].path == "2/4/4"  # past the last zoom (3): the leaf that holds it
