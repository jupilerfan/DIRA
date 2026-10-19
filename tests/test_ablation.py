# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `[ablation]` switches: labelers without tools, a pruned `read`, a memory without notes or
history, held-out tiles the loop never samples, the early-stop switch and the price table."""

import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from dira import config, loop, memory, read, spatial, stop, train
from dira import sample as sample_
from dira.agents import prompts, runner
from dira.agents.unit_server import job_tools
from dira.memory import Memory
from dira.project import Project, tile_ids
from tests.conftest import make_project_dir
from tests.fixtures import at_site, rasters
from tests.fixtures.fake_cli import install
from tests.fixtures.parts import World
from tests.fixtures.synthetic_project import fabricate, write_history

MODELS = ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-luna", "claude-opus-5", "claude-sonnet-5")


def make(root: Path, world: Path, ablation=None, advanced=None, **project) -> Project:
    cfg = make_project_dir(root / "dira", world, **project)
    config.save(cfg.project_dir, ablation=ablation or {}, advanced=advanced or {})
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    return Project(cfg.run_root)


def test_ablation_defaults_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "none.toml")
    home = tmp_path / "dira"
    project = {"image": "a.tif", "classes": ["x", "y"], "labelers": 12, "max_iters": 25}
    config.save(home, project=project, runner={"name": "copilot"})
    k = config.constants_for(config.load(home))
    assert k["early_stop"] is True and k["ablation"] == config.ABLATION
    config.save(
        home,
        ablation={"holdout_tiles": ["r0c3", "r0c1", "r0c3"], "tools": 0},
        advanced={"early_stop": False},
    )
    k = config.constants_for(config.load(home))
    assert k["ablation"]["holdout_tiles"] == ["r0c1", "r0c3"] and k["ablation"]["tools"] is False
    assert k["early_stop"] is False
    config.save(home, ablation={"zoomed": True})
    with pytest.raises(ValueError, match="unknown \\[ablation\\] keys: zoomed"):
        config.constants_for(config.load(home))
    (home / "config.toml").write_text(
        (home / "config.toml").read_text().replace("zoomed = true", "patch_units = 0")
    )
    with pytest.raises(ValueError, match="patch_units"):
        config.constants_for(config.load(home))


def test_read_tool_prunes_its_parameters(synthetic_project, tmp_path):
    ds = synthetic_project.pipeline.datasets
    unit = 2000
    full = read.tools(ds, unit)["read"]
    params = set(inspect.signature(full).parameters)
    assert {"bands", "buffer", "expression"} <= params and "image" not in params
    fixed = read.tools(ds, unit, zoom=False, patch_units=4)["read"]
    params = set(inspect.signature(fixed).parameters)
    doc = fixed.__doc__ or ""
    fixed = at_site(fixed, ds[0], unit)
    assert "buffer" not in params and "image" in params
    assert "image: true returns the 80 m wide image" in doc and "buffer:" not in doc
    out = fixed(image=True)
    assert isinstance(out, list) and len(out) == 2 and "80 m across" in out[0]
    assert isinstance(fixed(), str)  # the table is still there
    mono = read.tools(ds, unit, bands=False)["read"]
    params = set(inspect.signature(mono).parameters)
    mono = at_site(mono, ds[0], unit)
    assert not params & {"bands", "expression"}
    assert "true color only" in (mono.__doc__ or "") and "expression:" not in (mono.__doc__ or "")
    assert len(mono().splitlines()[0].split()) >= 3  # the true-color columns
    with pytest.raises(ValueError, match="true color only"):  # named, not silently dropped
        mono(expression="(nir - r) / (nir + r)")
    st = World(rasters.stack(tmp_path / "st.tif"))
    u = 2 * st.side + 2  # in the top-left sixteenth: only step 1 (d1) has data around it
    series = read.tools([st], u)["read"]
    assert {"period", "stat"} <= set(inspect.signature(series).parameters)
    step = read.tools([st], u, timeseries=False)["read"]
    assert not set(inspect.signature(step).parameters) & {"period", "stat"}
    step = at_site(step, st, u)
    assert "Dates," not in (step.__doc__ or "") and "clearest date" in (step.__doc__ or "")
    assert len(step().splitlines()) == 2  # header and the clearest step only
    assert step(buffer=4 * st.unit_m)[0].startswith("2024-06-15, ")
    with pytest.raises(ValueError, match="one date"):
        step(period=["2024-06-15"])


def test_memory_without_notes_or_history(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    m = Memory(root)
    m.add("brief", "", "system", 0, "toy world")
    m.add("note", "1", "j0_00", 0, "green is forest")
    meta = {"tile": "r0c1", "label": "crop", "model": "grass", "oof_confidence": 0.9}
    tid = m.add(
        "mistake", "1/1/1", "system", 1, unit=7, meta=meta | {"labeler_reason": "it was green"}
    )
    m.reopen(tid, "mistake", 2, meta | {"labeler_reason": "still green"})
    rec = m.state()[tid]
    assert "earlier reason: still green" in m.line(rec) and "reopened: 1" in m.line(rec)
    assert "earlier opening 1" in m.render(rec)
    bare = Memory(root, notes=False, history=False)
    rec = bare.state()[tid]
    line = bare.line(rec)
    assert "earlier reason" not in line and "reopened" not in line and "model says: grass" in line
    assert bare.render(rec).count("\n") == 1

    def tools(mem):
        return memory.tools(
            mem,
            "j2_00",
            lambda u: None,
            ds=SimpleNamespace(side=64),
            classes=["crop", "grass"],
            labels=lambda: (np.array([], dtype=int), np.array([], dtype=int)),
            iteration=2,
            locate=lambda r, x, y: r,
        )

    full = tools(m)
    assert "write_memory" in full and "# Notes (1" in full["read_memory"]()
    assert "newest notes" in (full["read_memory"].__doc__ or "")
    pruned = tools(bare)
    assert set(pruned) == {"read_memory", "claim_task"}
    digest = pruned["read_memory"]()
    assert "# Notes" not in digest and "green is forest" not in digest
    assert "notes" not in (pruned["read_memory"].__doc__ or "")
    assert "green is forest" not in pruned["read_memory"](path="")
    with pytest.raises(ToolError, match="kind must be one of"):
        pruned["read_memory"](kind="note")
    m.pick([tid], "j2_01")
    m.done(tid, "j2_01", "label: crop")
    assert tid in full["read_memory"](path="1") and tid not in pruned["read_memory"](path="1")


@pytest.mark.parametrize("transport", ["acp", "cli"])
def test_labelers_without_tools_get_one_image_each(tmp_path, world, monkeypatch, transport):
    install(tmp_path, monkeypatch.setenv, FAKE_ERROR="0.0", FAKE_ABSTAIN="0.0")
    off = {"tools": False, "mistakes": False, "notes": False, "history": False}
    advanced = {"iters_per_epoch": 0, "early_stop": False, "transport": transport}
    p = make(tmp_path, world, ablation=off, advanced=advanced, labelers=6)
    assert p.labeler_tools() == () and p.status()["ablation"]["tools"] is False
    log = loop.run(p, 1)
    it0 = log[0]
    assert it0["label"]["n"] == 6 and it0["label"]["failed"] == 0
    assert it0["label"]["unclaimed"] == 0 and it0["label"]["labeled"] == 6
    assert not (p.it_dir(0) / "judge.json").exists()
    assert it0["sample"]["n_reviews"] == 0 and not it0["sample"]["stop"]
    assert "early stop off" in it0["sample"]["reason"]
    jobs = sorted((p.root / "iterations" / "000" / "runs" / "label").glob("j0_*"))
    assert len(jobs) == 6
    for d in jobs:
        assert (d / "patch.png").exists() and not (d / "tools.jsonl").exists()
        res = json.loads((d / "result.json").read_text())
        assert res["ok"] and res["price_date"] == runner.PRICE_DATE
        prompt = (d / "prompt.md").read_text()
        assert "Attached is one image" in prompt and "claim_task" not in prompt
    labels = p.labels()
    seeds = {
        int(x.unit) for x in Memory(p.root).tasks() if x.creator == "seed" and x.unit is not None
    }
    assert set(labels["unit"]) == seeds and len(seeds) == 6
    truth = np.load(Path(p.meta["image"]).with_name("truth.npy")).reshape(-1)
    assert (truth[labels["unit"].to_numpy()] == labels["label"].to_numpy()).mean() > 0.6
    task = next(x for x in Memory(p.root).tasks() if x.unit is not None)
    assert set(task.meta) == {"tile", "lat", "lon"}  # a task line never shows the map's guess


def test_holdout_tiles_are_never_sampled_but_still_mapped(tmp_path, world):
    held = ["r0c0", "r0c1", "r0c2", "r0c3", "r1c1", "r1c3", "r2c3", "r3c1"]
    p = make(tmp_path, world, ablation={"holdout_tiles": held})
    assert p.holdout == set(held) and len(p.train_tiles) == 8 and p.status()["n_holdout_tiles"] == 8
    ds = p.pipeline.dataset
    assert tile_ids(ds, [0, 5, 13]) == ["r0c0", "r1c1", "r3c1"]  # a block number from before
    fabricate(p, n_mistakes=3)
    assert not set(ds.tile_of(p.labels()["unit"].to_numpy())) & set(held)
    train.train(p)
    mc = np.load(p.it_dir(0) / "map_class.npy")
    assert (mc[ds.units_of_tiles(held)] >= 0).all()  # the map covers the held-out tiles
    out = sample_.sample(p)
    sites = np.asarray(out["next_sites"], dtype=int)
    assert len(sites) == p.k["batch_size"] and not set(ds.tile_of(sites)) & set(held)
    m = p.memory()
    tasked = [x.unit for x in m.tasks() if x.unit is not None]
    assert not set(ds.tile_of(tasked)) & set(held)
    gid = m.add("explore", "", "judge", 1, "find water", meta={"view": None})
    m.pick([gid], "j1_00")
    ex = spatial.Explorer(p, p.pipeline, m, "j1_00")
    with pytest.raises(ToolError, match="held out"):
        ex.locate(m.state()[gid], 10.0, 10.0)  # the top-left tile, r0c0
    with pytest.raises(ValueError, match="holdout_tiles are not tiles of the grid"):
        make(tmp_path / "bad", world, ablation={"holdout_tiles": ["r9c9"]})


def test_early_stop_off_runs_to_the_iteration_cap(synthetic_project):
    p = synthetic_project
    p.meta["constants"] |= {"max_iters": 20, "n_max": 1000, "early_stop": False}
    write_history(p, [(0.8, 0.2, 7)] * 6)
    out = stop.stop_check(p)
    assert not out["stop"] and "early stop off" in out["reason"]
    write_history(p, [(0.8, 0.2, 10)] * 3)
    assert not stop.stop_check(p)["stop"]
    p.meta["constants"]["early_stop"] = True
    assert stop.stop_check(p)["reason"] == "judge scored 10 twice in a row"


def test_labeler_tools_and_prompts_follow_the_ablation(tmp_path, world):
    p = make(
        tmp_path,
        world,
        ablation={"notes": False, "mistakes": False, "web": False},
        advanced={"iters_per_epoch": 0},
    )
    assert p.labeler_tools() == ("read", "read_memory", "claim_task")
    job = p.unit_job("x", p.root / "j", {}, "labeler")
    assert job.tools == p.labeler_tools() and not job.web and not p.web
    assert set(job_tools(p, None, None)) == set(p.labeler_tools())
    params = inspect.signature(job_tools(p, None, None)["read"]).parameters
    assert {"path", "x", "y"} <= set(params)  # every labeler with tools has views, judge or not
    text = prompts.labeler(p.pipeline, "B", mistakes=False, judge=False, notes=False, history=False)
    full = prompts.labeler(p.pipeline, "B", web=True)
    for rule in (
        "the web",
        "review_mistake",
        "`explore` task",
        "write_memory",
        "reopened task",
        "10 out of 10",
    ):
        assert rule not in text and rule in full, rule
    assert "unknown" in full and "or unknown." in full
    sure = prompts.labeler(p.pipeline, "B", abstain=False)
    assert "unknown" not in sure and "commit to the likeliest" in sure
    assert prompts.label_schema(p.pipeline) is prompts.LABEL_SCHEMA
    enum = prompts.label_schema(p.pipeline, abstain=False)["properties"]["label"]["enum"]
    assert enum == prompts.answers(p.pipeline) and "unknown" not in enum
    patch = prompts.labeler_patch(p.pipeline, "brief", "cap", {"unit": 5, "lat": 1.0, "lon": 2.0})
    assert "label one location" in patch and "Attached is one image: cap" in patch
    assert (
        "claim_task" not in patch and "lon 2.00000, lat 1.00000" in patch and "the web" not in patch
    )
    cfg = config.load(p.project_dir)
    assert p.drift(cfg) == []
    config.save(p.project_dir, ablation={"notes": True})
    assert p.drift(config.load(p.project_dir)) == ["ablation"]


def test_runs_created_before_a_switch_keep_what_they_had(tmp_path, world):
    p = make(tmp_path, world)
    assert p.web and p.unit_job("x", p.root / "j", {}, "judge").web
    assert job_tools(p, None, None)["read"].places.anywhere
    constants = p.meta["constants"]
    del constants["ablation"]["web"], constants["ablation"]["at"]
    assert not p.web
    assert not job_tools(p, None, None)["read"].places.anywhere
    del constants["ablation"]
    assert not p.web


def test_price_table_covers_the_experiment_models():
    tokens = {"input": 1_000_000, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0}
    for m in MODELS:
        assert runner.price(tokens, m) == runner.PRICES_PER_M[m][0]
    assert runner.price(tokens, "sonnet") == runner.price(tokens, "claude-sonnet-5") == 2.0
    assert runner.price(tokens, "Opus") == 5.0 and runner.price(tokens, "gpt-x") is None
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", runner.PRICE_DATE)


def test_labelers_that_never_reach_the_unit_server_stop_the_run(tmp_path, world, monkeypatch):
    """Labelers that answer without a tool call (the CLI lost its MCP tools) fail; a whole
    iteration of them raises instead of leaving the run to retry a growing batch every iteration."""
    from dira import loop
    from tests.fixtures.fake_cli import install
    from tests.fixtures.synthetic_project import project

    p = project(tmp_path, world)
    install(tmp_path, monkeypatch.setenv, FAKE_MODE="blind")
    with pytest.raises(RuntimeError, match="reached the unit server"):
        loop.iterate(p)
    assert len(p.labels()) == 0 and p.iteration == 0
