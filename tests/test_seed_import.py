# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`[project] seed_from`: a run that starts from another run's first batch of labels."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dira import config, loop
from dira.memory import Memory
from dira.project import Project
from tests.conftest import make_project_dir
from tests.fixtures.fake_cli import calls, install


def donor_run(tmp_path: Path, world: Path, name: str = "donor", **advanced) -> Project:
    """A run whose seed batch is labeled from the world's truth, one site abstained."""
    cfg = make_project_dir(tmp_path / name, world)
    if advanced:
        config.save(cfg.project_dir, advanced=advanced)
        cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    loop.seed(p)
    truth = np.load(Path(p.meta["image"]).with_name("truth.npy")).reshape(-1)
    mem = Memory(p.root)
    rows = []
    for i, rec in enumerate(mem.tasks("open")):
        job, unit = f"j0_{i:02d}", int(rec.unit or 0)
        label = -1 if i == 0 else int(truth[unit])
        mem.pick([rec.id], job)
        mem.done(rec.id, job, f"label: {label}")
        rows.append(
            {
                "unit": unit,
                "label": label,
                "confidence": "high",
                "reason": f"site {i}",
                "iteration": 0,
                "dropped": i == 1,  # a later review dropped it: the recipient starts clean
                "job": job,
            }
        )
    p.write_labels(pd.DataFrame(rows))
    return p


def test_recipient_starts_from_the_donors_first_batch(tmp_path, world, monkeypatch):
    donor = donor_run(tmp_path, world)
    cfg = make_project_dir(tmp_path / "dira", world, seed_from=str(donor.root))
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    mem = Memory(p.root)
    batch = p.k["batch_size"]
    tasks = mem.tasks()
    assert len(tasks) == batch and all(x.status == "done" for x in tasks)
    assert mem.live_units() == set()
    assert p.meta["active_blocks"] == donor.meta["active_blocks"]
    mine, theirs = p.labels(), donor.labels()
    cols = ["unit", "label", "confidence", "reason"]
    assert mine[cols].reset_index(drop=True).equals(theirs[cols].reset_index(drop=True))
    assert (mine["iteration"] == 0).all() and not mine["dropped"].any()
    assert mine["job"].str.startswith("demo:j0_").all()
    assert set(mem.claims()) == set(mine["job"])
    install(tmp_path, monkeypatch.setenv)
    out = loop.iterate(p)
    assert calls(tmp_path) == calls(tmp_path, "judge")  # no labeler ran: the batch was imported
    assert out["label"]["n"] == 0 and out["label"]["total_labels"] == batch - 1
    assert len(pd.read_parquet(p.root / "iterations" / "000" / "labels.parquet")) == batch - 1
    assert (p.root / "iterations" / "000" / "map_class.npy").exists()
    assert len(out["sample"]["next_sites"]) == batch
    again = loop.iterate(p)
    s = again["label"]
    assert s["n"] == batch and p.iteration == 2
    assert len(p.labels()) == batch + s["labeled"] + s["abstained"]
    assert p.drift(config.load(cfg.project_dir)) == []
    config.save(cfg.project_dir, project={"seed_from": ""})
    assert p.drift(config.load(cfg.project_dir)) == []  # consumed at create: never drift


def test_import_refuses_a_foreign_donor(tmp_path, world):
    from dira.demo import make_world

    other = donor_run(tmp_path, world, "other", seed=1)
    cfg = make_project_dir(tmp_path / "a", world, seed_from=str(other.root))
    with pytest.raises(ValueError, match="seed 1 differs"):
        loop.create(cfg.run_root, cfg)
    small = donor_run(tmp_path, make_world(tmp_path / "small" / "demo.tif", size=128), "small")
    cfg = make_project_dir(tmp_path / "b", world, seed_from=str(small.root))
    with pytest.raises(ValueError, match="n_units differs"):
        loop.create(cfg.run_root, cfg)
    empty = make_project_dir(tmp_path / "empty", world)
    loop.create(empty.run_root, empty)
    cfg = make_project_dir(tmp_path / "c", world, seed_from=str(empty.run_root))
    with pytest.raises(ValueError, match="not a run with labels"):
        loop.create(cfg.run_root, cfg)
