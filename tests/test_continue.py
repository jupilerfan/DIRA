# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Edits a user makes to a live run, and a new run that continues a finished one."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from dira import config, loop, memory
from dira.memory import Memory
from dira.project import Project
from tests.fixtures.fake_cli import install
from tests.fixtures.synthetic_project import fabricate


def test_set_brief_replaces_the_brief_in_the_next_prompt(synthetic_project):
    mem = Memory(synthetic_project.root)
    mem.set_brief("Water is dark blue; fields are yellow.")
    text = "\n".join(memory.briefing(mem, "j0_00"))
    assert "Water is dark blue" in text and len(mem.of_kind("brief")) == 2


def test_edit_labels_keeps_a_user_label(synthetic_project):
    p = synthetic_project
    fabricate(p, n_mistakes=0)
    unit = int(p.labels()["unit"].iloc[0])

    def relabel(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[df["unit"] == unit, "label"] = 3
        df.loc[df["unit"] == unit, "job"] = "user"
        return df

    p.edit_labels(relabel)
    row = p.labels().set_index("unit").loc[unit]
    assert row["label"] == 3 and row["job"] == "user"


def test_continue_from_carries_labels_and_notes(synthetic_project, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = synthetic_project
    loop.run(p, 1)
    Memory(p.root).add("note", "", "user", 1, "The north road is built, not field.")
    Memory(p.root).retract(Memory(p.root).add("note", "", "user", 1, "Ignore the lake."))
    before = p.active_labels().drop_duplicates("unit", keep="last")

    cfg = config.load(p.snapshot.project_dir)
    # two labelers a round: the carried labels alone exceed what the new run labels
    new = {"name": "s2", "continue_from": str(p.root), "labelers": 2}
    config.save(cfg.project_dir, project=new)
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    q = Project(cfg.run_root)

    after = q.labels()
    assert set(after["unit"]) == set(before["unit"]) and (after["iteration"] == 0).all()
    assert after["job"].str.startswith(f"{p.root.name}:").all()
    mem = Memory(q.root)
    assert any("north road" in x.text for x in mem.notes())
    assert not any("lake" in x.text for x in mem.notes())
    assert mem.tasks() and not mem.tasks("open")

    r = loop.iterate(q)  # nothing left to label at iteration 0: it trains on the carried labels
    assert r["label"]["n"] == 0 and r["train"]["n_labels"] == len(after)
    assert q.k["n_max"] == q.k["batch_size"] * q.k["max_iters"] + len(after)
    assert not r["sample"]["stop"], r["sample"]["reason"]


def test_a_user_label_made_during_an_iteration_outranks_the_labeler(
    synthetic_project, tmp_path, monkeypatch
):
    install(tmp_path, monkeypatch.setenv)
    p = synthetic_project
    loop.seed(p)
    unit = next(int(x.unit) for x in Memory(p.root).tasks("open") if x.unit is not None)
    row = {"unit": unit, "label": 3, "confidence": "high", "reason": "mine", "iteration": 0}
    row |= {"dropped": False, "job": "user", "answer": p.meta["classes"][3]}
    p.edit_labels(lambda df: pd.concat([df, pd.DataFrame([row])], ignore_index=True))
    loop.iterate(p)
    at = p.labels()[lambda d: d["unit"] == unit]
    assert at["job"].tolist() == ["user"] and at["label"].tolist() == [3]


def test_a_failed_continue_from_leaves_no_run(synthetic_project):
    p = synthetic_project
    cfg = config.load(p.snapshot.project_dir)
    config.save(cfg.project_dir, project={"name": "s2", "continue_from": str(p.root)})
    cfg = config.load(cfg.project_dir)
    try:
        loop.create(cfg.run_root, cfg)  # the donor has no labels yet
    except ValueError as exc:
        assert "no labels" in str(exc)
    else:
        raise AssertionError("create should fail")
    assert not cfg.run_root.exists()


@pytest.mark.parametrize("old", ["cell", "block"])
def test_a_run_saved_with_cells_or_blocks_still_loads(synthetic_project, old):
    p = synthetic_project
    fabricate(p, n_mistakes=0)
    p.meta["constants"]["ablation"]["holdout_tiles"] = [5]  # a block number, row by row
    p.save()
    back = {v: k for k, v in config.OLD_KEYS.items() if old in k}
    meta = p.root / "project.json"
    meta.write_text(json.dumps(config.renamed(json.loads(meta.read_text()), back)))
    assert f'"holdout_{old}s"' in meta.read_text()
    Memory(p.root).add("label", "1/1/1", "seed", 0, unit=650, meta={old: 7})
    q = Project(p.root)
    assert q.status()["n_tiles"] == 16 and q.holdout == {"r1c1"}
    m = Memory(q.root)
    line = m.line(m.tasks("open")[-1])
    assert "unit: 650" in line and f"{old}:" not in line and "tile: 7" not in line
