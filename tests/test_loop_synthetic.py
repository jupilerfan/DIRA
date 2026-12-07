# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import rasterio

from dira import check, config, export, loop
from dira import labels as lab
from dira.agents.runner import read_jsonl
from dira.label import label
from dira.run import Run
from tests.fixtures.fake_cli import calls, install
from tests.fixtures.synthetic_run import cell, make_project_dir, make_run

ASK = {"tasks": [{"part": "whole", "hint": "find water the map misses"}]}


def jobs_of(p: Run, t: int) -> list[Path]:
    return sorted((p.root / "iterations" / f"{t:03d}" / "runs" / "label").glob("j*"))


def test_two_iterations_label_their_picks_train_a_map_and_resume(tmp_path, world, monkeypatch):
    install(
        tmp_path,
        monkeypatch.setenv,
        FAKE_SEED="1",
        FAKE_ERROR="0.1",
        FAKE_NOTE="1",
        FAKE_ASK=json.dumps(ASK),
    )
    p = make_run(tmp_path, world, labelers=8)
    batch = p.settings["batch_size"]
    t0 = time.time()
    log = loop.run(p, 2)
    wall = time.time() - t0
    assert [r["iteration"] for r in log] == [0, 1] and p.iteration == 2
    assert log[0]["sample"]["picks"] == batch and log[0]["sample"]["by_sampler"] == {
        "LeastSure": batch
    }
    assert log[1]["sample"]["by_sampler"]["Asker"] == 1
    for r in log:
        assert r["label"]["n"] == batch and r["label"]["committed"] == batch
        assert r["label"]["failed"] == r["label"]["no_pick_label"] == 0
        assert r["label"]["labels"] == batch and r["label"]["notes"] == batch
    assert log[0]["train"]["changed"] is None and log[1]["train"]["changed"] is not None
    rows = p.labels()
    assert len(rows) == 4 * batch and rows["label"].notna().sum() == 2 * batch
    assert set(rows["label"].dropna()) <= set(p.pipeline.classes)
    assert {g.geom_type for g in rows["geometry"]} == {"Point", "Polygon"}
    for d in jobs_of(p, 0) + jobs_of(p, 1):
        assert {r["tool"] for r in read_jsonl(d / "tools.jsonl")} == {"read", "draw"}
        prompt = (d / "prompt.md").read_text()
        assert "# Your pick" in prompt and "# Brief" in prompt and "unknown" in prompt
        assert "search and fetch the web" in prompt
    asker = [d for d in jobs_of(p, 1) if "find water" in (d / "prompt.md").read_text()]
    assert len(asker) == 1
    truth = np.load(Path(p.meta["image"]).with_name("truth.npy")).reshape(-1)
    mc = np.load(p.root / "iterations" / "001" / "map_class.npy")
    assert (mc == truth).mean() > 0.6
    out_dir = Path(p.meta["out_dir"])
    assert {f.name for f in out_dir.iterdir()} == {"map.tif", "labels.parquet", "report.md"}
    assert p.read_progress()["iterations_done"] == 2
    ledger = read_jsonl(p.root / "ledger.jsonl")
    assert {e["stage"] for e in ledger} == {"label", "ask"} and calls(tmp_path, "ask") == 1
    n_calls = calls(tmp_path)
    p2 = Run(p.root)
    p2.meta["iteration"] = 1
    p2.save()
    out = label(p2)
    assert calls(tmp_path) == n_calls and out == log[1]["label"]
    assert json.loads((p.it_dir(1) / "label_summary.json").read_text()) == out
    assert len(p2.labels()) == len(rows) and read_jsonl(p.root / "ledger.jsonl") == ledger
    assert wall < 90, wall


def test_polygon_labels_train_a_map(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_SEED="2", FAKE_SHAPE="polygon", FAKE_ERROR="0")
    p = make_run(tmp_path, world, labelers=6)
    log = loop.run(p, 2)
    assert all(r["label"]["committed"] == 6 for r in log)
    assert {g.geom_type for g in p.labels()["geometry"]} == {"Polygon"}
    truth = np.load(Path(p.meta["image"]).with_name("truth.npy")).reshape(-1)
    mc = np.load(p.root / "iterations" / "001" / "map_class.npy")
    assert (mc == truth).mean() > 0.6


def test_a_job_that_misses_its_pick_or_fails_commits_nothing(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_MISS="1", FAKE_NOTE="1")
    p = make_run(tmp_path, world, labelers=3)
    log = loop.run(p, 1)
    assert log[0]["label"]["no_pick_label"] == 3 and log[0]["label"]["committed"] == 0
    assert p.labels().empty
    assert all(len(lab.load(d / "labels.parquet")) == 2 for d in jobs_of(p, 0))
    monkeypatch.delenv("FAKE_MISS")
    monkeypatch.setenv("FAKE_EXIT", "1")
    log = loop.run(p, 1)
    assert log[0]["label"]["failed"] == 3 and p.labels().empty
    assert all(len(lab.load(d / "labels.parquet")) == 2 for d in jobs_of(p, 1))
    n_calls, ledger = calls(tmp_path), read_jsonl(p.root / "ledger.jsonl")
    p.meta["iteration"] = 0
    p.save()
    assert label(Run(p.root))["no_pick_label"] == 3 and calls(tmp_path) == n_calls
    assert read_jsonl(p.root / "ledger.jsonl") == ledger


def test_a_run_without_trainer_labels_its_listed_places_and_stops(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    ds = rasterio.open(world)
    pts = [list(cell(ds, u)) for u in (5, 700, 2000)]
    sites = [pts[0], *pts] + [[0.0, 0.0]]
    cfg = make_project_dir(tmp_path / "dira", world, sites=sites, labelers=2)
    rep = check.check(cfg)
    assert rep["ok"] and rep["pipeline"]["trainer"] is None and "encoder" not in rep["timings"]
    loop.create(cfg.run_root, cfg)
    p = Run(cfg.run_root)
    log = loop.run(p, 4)
    assert [r["label"]["committed"] for r in log[:2]] == [2, 1]
    assert log[2]["stop"]["stop"] and "picked nothing" in log[2]["stop"]["reason"]
    got = sorted([round(g.x, 6), round(g.y, 6)] for g in p.labels()["geometry"])
    assert got == sorted([round(a, 6), round(b, 6)] for a, b in pts)
    assert not list(p.root.glob("iterations/*/train.json"))
    prompt = (jobs_of(p, 0)[0] / "prompt.md").read_text()
    assert prompt.split("\n")[0] == "Label one place."
    out = Path(p.meta["out_dir"])
    assert not (out / export.FILES["map"]).exists() and (out / export.FILES["labels"]).exists()
    assert "makes no map" in (out / export.FILES["report"]).read_text()
    more = [*sites, list(cell(ds, 1500))]
    again = make_project_dir(tmp_path / "again", world, sites=more, continue_from=str(p.root))
    loop.create(again.run_root, again)
    log = loop.run(Run(again.run_root), 3)
    assert log[0]["label"]["committed"] == 1 and log[1]["stop"]["stop"]
    small = config.trial(cfg, labelers=1)
    loop.create(small.run_root, small)
    log = loop.run(Run(small.run_root), 3)
    assert [r["label"]["n"] for r in log if "label" in r] == [1, 1] and log[-1]["stop"]["stop"]


def test_a_run_stops_once_the_map_changed_little_for_three_iterations(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    p = make_run(tmp_path, world, labelers=2, max_iters=6, advanced={"timeout_s": 60, "eps": 1.0})
    log = loop.run(p, 6)
    assert [r["stop"]["stop"] for r in log] == [False, False, False, False, True]
    assert "label" not in log[-1] and p.read_progress()["iterations_done"] == 4
    assert log[-1]["stop"]["reason"] == "under 100% of the map changed for 3 iterations"


class Cli(NamedTuple):
    labelers: int
    after: dict[str, str]
    present: set[str]
    absent: set[str]
    reasoning: int
    priced: bool


CLIS = {
    "copilot": Cli(
        4,
        {"--available-tools": "unit-read", "--allow-tool": "unit"},
        {"--disable-builtin-mcps", "--no-custom-instructions"},
        {"--allow-all-tools", "web_search", "web_fetch"},
        300,
        False,
    ),
    "claude": Cli(
        2,
        {"--permission-mode": "dontAsk", "--tools": "", "--allowedTools": "mcp__unit__*"},
        {"--strict-mcp-config"},
        set(),
        0,
        True,
    ),
    "codex": Cli(
        2,
        {"--sandbox": "read-only"},
        {
            "--ignore-user-config",
            "features.shell_tool=false",
            'web_search="disabled"',
            'mcp_servers.unit.enabled_tools=["read", "draw"]',
        },
        set(),
        300,
        False,
    ),
}


@pytest.mark.parametrize("cli", CLIS)
def test_each_cli_runs_jobs_with_only_read_and_draw(tmp_path, world, monkeypatch, cli):
    want = CLIS[cli]
    install(tmp_path, monkeypatch.setenv, cli)
    p = make_run(
        tmp_path,
        world,
        runner={"name": cli},
        labeler={"capabilities": [], "image_budget": 3},
        sampler={"capabilities": []},
        labelers=want.labelers,
    )
    log = loop.run(p, 1)
    assert log[0]["label"]["committed"] == want.labelers
    for d in jobs_of(p, 0):
        argv = json.loads((d / "argv.json").read_text())
        assert {f: argv[argv.index(f) + 1] for f in want.after} == want.after
        assert want.present <= set(argv) and not want.absent & set(argv)
        prompt = (d / "prompt.md").read_text()
        assert "search and fetch the web" not in prompt
        assert "Image budget for this task: 3 images." in prompt
        res = json.loads((d / "result.json").read_text())
        assert res["ok"] and res["runner"] == cli and res["attempts"] == 1
        assert res["tokens"]["input"] == 1000 and res["tokens"]["output"] == 500
        assert res["tokens"]["reasoning"] == want.reasoning
        assert (res["cost_usd"] is not None) == want.priced


@pytest.mark.parametrize(
    "env, tokens, scratch, token",
    [
        pytest.param({}, {"octo": "mine"}, True, "mine", id="selected-account"),
        pytest.param({}, {"other": "theirs"}, False, None, id="other-account"),
        pytest.param(
            {"CODESPACES": "true", "GITHUB_TOKEN": "injected"}, {}, False, None, id="codespaces"
        ),
    ],
)
def test_copilot_jobs_sign_in_only_as_the_selected_account(
    tmp_path, world, monkeypatch, env, tokens, scratch, token
):
    install(tmp_path, monkeypatch.setenv, "copilot")
    mine = tmp_path / "copilot-home"
    mine.mkdir()
    (mine / "config.json").write_text(
        json.dumps(
            {
                "lastLoggedInUser": {"host": "https://github.com", "login": "octo"},
                "copilotTokens": {f"https://github.com:{k}": v for k, v in tokens.items()},
            }
        )
    )
    for key, value in {"COPILOT_HOME": str(mine), **env}.items():
        monkeypatch.setenv(key, value)
    p = make_run(tmp_path, world, runner={"name": "copilot"}, labelers=1)
    loop.run(p, 1)
    (job,) = jobs_of(p, 0)
    seen = json.loads((job / "home.json").read_text())
    assert (seen["COPILOT_HOME"] != str(mine), seen["COPILOT_GITHUB_TOKEN"]) == (scratch, token)


def test_a_copilot_prompt_past_the_command_line_limit_reaches_the_cli(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "copilot")
    p = make_run(tmp_path, world, labelers=1)
    (p.root / "BRIEF.md").write_text("Fields é. " * 20_000, encoding="utf-8")
    log = loop.run(p, 1)
    assert log[0]["label"]["committed"] == log[0]["label"]["n"] > 0
