# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import pytest

from dira import config, loop
from dira.run import Run
from tests.fixtures.fake_cli import install
from tests.fixtures.synthetic_run import make_run


def follow(cfg, **project):
    config.save(cfg.project_dir, project=project)
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    return Run(cfg.run_root)


def test_continue_from_carries_labels_and_notes_into_a_run_that_maps(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_NOTE="1")
    p = make_run(tmp_path, world, labelers=3)
    cfg = config.load(p.snapshot.project_dir)
    with pytest.raises(ValueError, match="no labels"):
        follow(cfg, name="early", continue_from=str(p.root))
    assert not (cfg.run_root.parent / "early").exists()

    loop.run(p, 1)
    before = p.labels()
    assert before["label"].notna().sum() == 3 and before["label"].isna().sum() == 3
    q = follow(cfg, name="s2", continue_from=str(p.root), labelers=2)
    after = q.labels()
    assert [g.wkb for g in after["geometry"]] == [g.wkb for g in before["geometry"]]
    assert after["label"].tolist() == before["label"].tolist()
    assert after["note"].tolist() == before["note"].tolist()
    assert (after["job"] == p.root.name + ":" + before["job"]).all()
    assert (after["id"] == p.root.name + ":" + before["id"]).all()
    assert (after["iteration"] == 0).all()

    r = loop.iterate(q)
    assert r["label"]["n"] == 2 and r["label"]["committed"] == 2
    assert r["train"]["n_labels"] == 5 and q.labels()["label"].notna().sum() == 5
    assert not r["stop"]["stop"], r["stop"]["reason"]

    first, *rest = p.meta["classes"]
    with pytest.raises(ValueError, match="classes differ"):
        follow(cfg, name="s3", continue_from=str(p.root), classes=[*rest, first])
    assert not (cfg.run_root.parent / "s3").exists()
