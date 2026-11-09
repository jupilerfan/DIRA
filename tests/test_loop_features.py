# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Two iterations with every mechanism on: notes, a sampler that asks an agent, region tasks
pinned by their labelers, and labeled places sent back."""

import json

from dira import loop
from dira.agents.runner import read_jsonl
from dira.memory import Memory
from tests.fixtures.fake_cli import install
from tests.fixtures.synthetic_project import project

MEMORY = {"unit-read", "unit-read_memory", "unit-write_memory"}
ASK = {"tasks": [{"path": "", "hint": "find water the map misses"}]}


def test_all_features_two_iterations(tmp_path, world, monkeypatch):
    install(
        tmp_path,
        monkeypatch.setenv,
        FAKE_ERROR="0.3",
        FAKE_NOTE="1",
        FAKE_ASK=json.dumps(ASK),
    )
    p = project(tmp_path, world, labelers=8)
    settings = p.settings
    log = loop.run(p, 2)
    it, it1 = p.root / "iterations" / "000", p.root / "iterations" / "001"
    assert log[0]["label"]["failed"] == 0 and log[0]["label"]["notes"] >= 1
    assert log[0]["label"]["found"] == 0 and log[1]["label"]["found"] == 1
    assert all(lg["label"]["unlocated"] == 0 for lg in log)
    assert len(log[0]["first"]["sites"]) == settings["batch_size"] and "first" not in log[1]
    explorers, again = [], []
    for d in sorted((it1 / "runs" / "label").glob("*")):
        recs = read_jsonl(d / "tools.jsonl")
        tools = [r["tool"] for r in recs]
        views = [r for r in recs if r["tool"] == "read" and r["args"].get("path") is not None]
        avail = json.loads((d / "argv.json").read_text())
        prompt = (d / "prompt.md").read_text()
        if "pin" in tools:  # a region task, pinned at x and y
            explorers.append(d.name)
            assert tools[:2] == ["read_memory", "read"] and "unit-pin" in avail
            assert len(views) == 4 and "write_memory" in tools and "`pin`" in prompt
        else:
            assert "unit-pin" not in avail and "`pin`" not in prompt
        if json.loads((d / "result.json").read_text())["data"]["reason"].startswith("again:"):
            again.append(d.name)  # the claim showed the place's earlier labels
    assert len(explorers) == 1
    nx0 = json.loads((it / "next.json").read_text())
    assert nx0["n_region"] == 1  # the asker's region task counts against the batch
    posted = sum(len(v) for v in nx0["tasks"].values())
    assert posted == settings["batch_size"] and len(nx0["tasks"]["Asker"]) == 1
    assert nx0["n_relabel"] == len(nx0["tasks"].get("Disputed", [])) == len(again)
    s1 = log[1]["label"]
    assert s1["n"] == settings["batch_size"] and s1["relabeled"] == len(again)
    run_dirs = sorted((it / "runs" / "label").glob("*"))
    for d in run_dirs:
        tools = read_jsonl((d / "tools.jsonl"))
        read = [r for r in tools if r["tool"] == "read"]
        assert [r["n_images"] for r in read] == [0, 1]
        assert [r["tool"] for r in tools[:2]] == ["read", "read"]  # the task is in the prompt
        argv = json.loads((d / "argv.json").read_text())  # one `copilot -p` process per job
        avail = argv[argv.index("--available-tools") + 1 :]
        assert MEMORY <= set(avail) and {"web_search", "web_fetch"} <= set(avail)
        assert "unit-pin" not in avail  # a place task has its site
        assert "--allow-all-urls" in argv and "--acp" not in argv
        prompt = (d / "prompt.md").read_text()
        assert "# Your task\nM" in prompt and "# Brief" in prompt and "Judge" not in prompt
        assert "search and fetch the web" in prompt
    (ask,) = sorted((it / "runs" / "ask").glob("a*"))  # the asker's one job, without tools
    argv = json.loads((ask / "argv.json").read_text())
    assert "--additional-mcp-config" not in argv and "--allow-all-urls" in argv
    m = Memory(p.root)
    st = m.state()
    memos = m.notes(st)
    assert len(memos) >= log[0]["label"]["notes"] >= 1
    assert sum(r.text.startswith("- fake note from") for r in memos) >= 1
    assert all(r.path for r in memos)  # every note names the view it applies to
    claims = [
        e
        for x in m.tasks(st=st)
        for e in x.events
        if e["op"] == "claim" and str(e["by"])[1:3] == "0_"  # iteration 0 jobs
    ]
    assert len(claims) == len(run_dirs)
    summary = json.loads((it / "train.json").read_text())
    assert summary["changed"] is None and summary["n_labels"] >= 1
    hint = ASK["tasks"][0]["hint"]  # the asker also posted the random first batch
    regions = [x for x in m.tasks(st=st) if x.meta.get("hint") == hint]
    assert len(regions) == 2 and regions[0].status == "done"
    assert regions[0].meta["found_by"] == regions[0].jobs[0] == regions[0].by == explorers[0]
    assert regions[0].at is not None and {"x", "y"} <= set(regions[0].meta)
    assert "predicted" not in regions[0].meta and "uncertainty" not in regions[0].meta
    assert {x.creator for x in regions} == {"Asker"}
    assert regions[0].events[-1]["text"].startswith("label: ") and regions[0].path.count("/") == 2
    assert regions[1].status == "open" and regions[1].iteration == 2  # the asker's next task
    assert nx0["min_sep_m"] == 140.0 and not log[0]["stop"]["stop"]


def test_a_run_without_capabilities_only_reads_and_labels(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_NOTE="1")
    p = project(tmp_path, world, labeler={"capabilities": []}, sampler={"capabilities": []})
    log = loop.run(p, 1)
    assert log[0]["label"]["failed"] == 0 and log[0]["label"]["notes"] == 0
    for d in sorted((p.root / "iterations" / "000" / "runs" / "label").glob("*")):
        argv = json.loads((d / "argv.json").read_text())
        avail = argv[argv.index("--available-tools") + 1 :]
        assert avail[0] == "unit-read" and "--disable-builtin-mcps" in argv
        off = {"unit-read_memory", "unit-write_memory", "web_search", "web_fetch"}
        assert not off & set(avail)
        prompt = (d / "prompt.md").read_text()
        assert "read_memory" not in prompt and "write_memory" not in prompt
        assert "search and fetch the web" not in prompt
        assert {r["tool"] for r in read_jsonl(d / "tools.jsonl")} == {"read"}
    (ask,) = (p.root / "iterations" / "000" / "runs" / "ask").glob("a*")
    argv = json.loads((ask / "argv.json").read_text())
    assert "--disable-builtin-mcps" in argv and "--allow-all-urls" not in argv
    assert argv[argv.index("--available-tools") + 1] == "dira-none"  # not every built-in tool
