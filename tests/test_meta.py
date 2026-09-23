# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Task records: the fields a posted task carries, before and after a map exists."""

from dira import meta
from dira.memory import Memory
from tests.fixtures.synthetic_project import fabricate as _fabricate


def test_describe_fields_before_and_after_a_map(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    units = pipeline.units_in(pipeline.cell_ids)[:3]
    rows = meta.describe(p, units)
    assert [r["cell"] for r in rows] == [int(pipeline.unit_cell[u]) for u in units]
    assert all(r["labels_in_cell"] == 0 and "predicted" not in r for r in rows)
    _fabricate(p, n_mistakes=2)
    cell = int(pipeline.unit_cell[units[0]])
    rows = meta.describe(p, units)
    r = rows[0]
    assert r["cell"] == cell and set(r) >= {"lat", "lon", "labels_in_cell"}
    assert r["predicted"] in pipeline.classes and 0 <= r["uncertainty"] <= 1
    assert r["runner_up"].rsplit(" ", 1)[0] in pipeline.classes
    labeled = p.active_labels()["unit"].to_numpy()
    assert r["labels_in_cell"] == int((pipeline.unit_cell[labeled] == cell).sum())
    m = Memory(p.root)
    ids = meta.post_tasks(p, m, units, "mistake", [{"label": "water"}] * 3)
    rec = m.state()[ids[0]]
    assert rec.kind == "mistake" and rec.creator == "system" and rec.status == "open"
    assert rec.meta["label"] == "water" and rec.iteration == 1  # the iteration that labels it
    assert rec.path == meta.leaf(p.pipeline.dataset, int(units[0])) and rec.path.count("/") == 2
    assert m.line(rec).startswith(f"{ids[0]} · mistake · unit: {int(units[0])} · cell: ")
    again = meta.post_tasks(p, m, units[:1], "uncertain")
    assert again == ids[:1] and m.state()[ids[0]].kind == "uncertain"  # the same unit reopens
    assert [h["kind"] for h in m.state()[ids[0]].history] == ["mistake", "uncertain"]
    gids = meta.post_explore(p, m, [{"task": "find water", "path": "2/4"}, {"task": "  "}])
    (g,) = (m.state()[i] for i in gids)
    assert g.kind == "explore" and g.creator == "judge" and g.path == "2/4" and g.unit is None
    assert g.text == "find water" and g.iteration == 1 and g.meta == {"view": "2/4"}
    assert m.line(g) == f"{g.id} · explore · path: 2/4 · view: 2/4 · task: find water"
