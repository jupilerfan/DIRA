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
    units = [int(u) for u in pipeline.units_in(pipeline.cell_ids)[:3]]
    _fabricate(p, n_mistakes=2)
    m = Memory(p.root)
    ids = meta.post(p, m, [Pick("mistake", unit=u, meta={"label": "water"}) for u in units], 1)
    rec = m.state()[ids[0]]
    assert set(rec.meta) == {"cell", "lat", "lon", "label"}  # no map guess, map or not
    assert rec.meta["cell"] == int(pipeline.unit_cell[units[0]])
    rec = m.state()[ids[0]]
    assert rec.kind == "mistake" and rec.creator == "system" and rec.status == "open"
    assert rec.meta["label"] == "water" and rec.iteration == 1  # the iteration that labels it
    assert rec.path == meta.leaf(p.pipeline.dataset, int(units[0])) and rec.path.count("/") == 2
    assert m.line(rec).startswith(f"{ids[0]} · mistake · unit: {int(units[0])} · cell: ")
    again = meta.post(p, m, [Pick("uncertain", unit=units[0])], 1)
    assert again == ids[:1] and m.state()[ids[0]].kind == "uncertain"  # the same unit reopens
    assert [h["kind"] for h in m.state()[ids[0]].history] == ["mistake", "uncertain"]
    region = Pick("explore", path="2/4", hint="find water", creator="judge", meta={"view": "2/4"})
    gids = meta.post(p, m, [region], 1)
    (g,) = (m.state()[i] for i in gids)
    assert g.kind == "explore" and g.creator == "judge" and g.path == "2/4" and g.unit is None
    assert g.text == "find water" and g.iteration == 1 and g.meta == {"view": "2/4"}
    assert m.line(g) == f"{g.id} · explore · path: 2/4 · view: 2/4 · task: find water"
