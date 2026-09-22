# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`dira.rollback`: a run returned to the start of an iteration continues as if the later
iterations had never run."""

from dira import loop, rollback
from dira.memory import Memory
from dira.project import Project
from tests.fixtures.fake_cli import install


def test_rollback_to_the_start_of_an_iteration(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = synthetic_project
    loop.run(p, 1)
    mem = Memory(p.root)
    st = mem.state()
    open_at_1 = {x.id for x in mem.tasks("open", st=st)}
    records_at_1 = len(mem.records(st))
    cells_at_1 = list(p.meta["active_cells"])
    labels_at_1 = p.labels()
    p = Project(p.root)
    loop.iterate(p)  # iteration 1: labels, reviews that drop iteration-0 labels, new tasks
    later = p.labels()
    assert p.iteration == 2 and later["dropped"].any() and len(later) > len(labels_at_1)
    out = rollback.rollback(p.root, 1)
    assert out["iterations_removed"] == [1] and out["labels_removed"] > 0
    p2 = Project(p.root)
    assert p2.iteration == 1 and [t for t, _ in p2.iterations()] == [0]
    assert p2.meta["active_cells"] == cells_at_1
    assert p2.labels().equals(labels_at_1)  # iteration 1's drops come undone
    st2 = Memory(p2.root).state()
    assert len(st2) == records_at_1 or len(Memory(p2.root).records(st2)) == records_at_1
    assert {x.id for x in Memory(p2.root).tasks("open", st=st2)} == open_at_1
    assert not any(str(e.get("by", "")).startswith("j1_") for x in st2.values() for e in x.events)
    judged = [x.iteration for x in Memory(p2.root).of_kind("judge", st2)]
    assert judged and set(judged) == {0}
    assert p2.read_progress()["finished"] is False and p2.read_progress()["stopped"] is True
    out2 = loop.iterate(p2)  # iteration 1 again, from the same open tasks
    assert out2["iteration"] == 1 and out2["label"]["n"] == p2.k["batch_size"]
    assert p2.iteration == 2 and (p2.root / "iterations" / "001" / "next.json").exists()
