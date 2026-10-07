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
    picks = [("MistakeSampler", Pick(u, meta={"review": True, "label": "water"})) for u in units]
    ids = meta.post(p, m, picks, 1)
    rec = m.state()[ids[0]]
    assert set(rec.meta) == {"tile", "lat", "lon", "label"}  # no map guess, map or not
    assert rec.meta["tile"] == pipeline.dataset.tile_of(units[:1])[0] == "r0c0"
    rec = m.state()[ids[0]]
    assert rec.kind == "review" and rec.creator == "MistakeSampler" and rec.status == "open"
    assert "review" not in rec.meta  # the flag picks the type; it is not a task field
    assert rec.meta["label"] == "water" and rec.iteration == 1  # the iteration that labels it
    assert rec.path == meta.leaf(p.pipeline.dataset, int(units[0])) and rec.path.count("/") == 2
    assert m.line(rec).startswith(f"{ids[0]} · review · unit: {int(units[0])} · tile: r0c0")
    again = meta.post(p, m, [("UncertaintySampler", Pick(units[0]))], 1)
    assert again == ids[:1] and m.state()[ids[0]].kind == "label"  # the same unit reopens
    assert [h["kind"] for h in m.state()[ids[0]].history] == ["review", "label"]
    region = Pick(path="2/4", meta={"hint": "find water", "view": "2/4"})
    gids = meta.post(p, m, [("JudgeSampler", region)], 1)
    (g,) = (m.state()[i] for i in gids)
    assert (
        g.kind == "explore" and g.creator == "JudgeSampler" and g.path == "2/4" and g.unit is None
    )
    assert g.text == "find water" and g.iteration == 1 and g.meta == {"view": "2/4"}
    assert m.line(g) == f"{g.id} · explore · path: 2/4 · view: 2/4 · task: find water"
