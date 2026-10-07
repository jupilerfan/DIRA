# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Two iterations with every mechanism on: notes, explorers, mistake reviews."""

import json

from dira import loop
from dira.agents.runner import read_jsonl
from dira.memory import Memory
from tests.fixtures.fake_cli import install
from tests.fixtures.synthetic_project import project

MEMORY = {"unit-read_memory", "unit-claim_task", "unit-write_memory", "unit-review_mistake"}


def test_all_features_two_iterations(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv, FAKE_ERROR="0.3", FAKE_NOTE="1", FAKE_EXPLORE="1")
    p = project(tmp_path, world, advanced={"new_blocks_per_iter": 2}, labelers=8)
    k = p.k
    log = loop.run(p, 2)
    it, it1 = p.root / "iterations" / "000", p.root / "iterations" / "001"
    assert log[0]["label"]["failed"] == 0 and log[0]["label"]["notes"] >= 1
    assert log[0]["label"]["found"] == 0 and log[1]["label"]["found"] == 1
    assert all(lg["label"]["unclaimed"] == 0 and lg["label"]["unlocated"] == 0 for lg in log)
    assert log[0]["label"]["seed"]["blocks"] and "seed" not in log[1]["label"]
    explorers, reviewers = [], []
    for d in sorted((it1 / "runs" / "label").glob("*")):
        recs = read_jsonl(d / "tools.jsonl")
        tools = [r["tool"] for r in recs]
        views = [r for r in recs if r["tool"] == "read" and r["args"].get("path") is not None]
        if tools.count("claim_task") == 2:  # an explore task claimed, then pinned at x and y
            explorers.append(d.name)
            assert tools[:3] == ["claim_task", "read_memory", "read"]  # briefed by the prompt
            assert len(views) == 4 and "write_memory" in tools
        if "review_mistake" in tools:
            reviewers.append(d.name)
            assert tools[:2] == ["claim_task", "read"]
            assert tools.index("review_mistake") > tools.index("read")
    assert len(explorers) == 1
    nx0 = json.loads((it / "next.json").read_text())
    assert nx0["n_explore"] == 1  # the judge's explore task counts against the batch
    posted = sum(len(v) for v in nx0["tasks"].values())
    assert posted == k["batch_size"] and len(nx0["tasks"]["JudgeSampler"]) == 1
    assert nx0["n_reviews"] == len(nx0["tasks"]["MistakeSampler"]) == len(reviewers) >= 1
    assert log[1]["label"]["n"] == k["batch_size"]  # one job per task, one iteration
    s1 = log[1]["label"]
    assert s1["reviewed"] == len(reviewers) and s1["corrected"] <= s1["reviewed"] - s1["defended"]
    assert s1["unreviewed"] == 0 and s1["refilled"] <= s1["defended"]
    run_dirs = sorted((it / "runs" / "label").glob("*"))
    for d in run_dirs:
        tools = read_jsonl((d / "tools.jsonl"))
        read = [r for r in tools if r["tool"] == "read"]
        assert [r["n_images"] for r in read] == [0, 1]
        assert [r["tool"] for r in tools[:2]] == ["claim_task", "read"]  # no read_memory first
    argv = json.loads((p.root / "acp" / "argv.json").read_text())  # the run's one Copilot process
    avail = argv[argv.index("--available-tools") + 1 :]
    assert MEMORY <= set(avail) and {"web_search", "web_fetch"} <= set(avail)  # web by default
    assert "--disable-builtin-mcps" not in argv and "--allow-all-urls" in argv
    sent = [json.loads(f.read_text()) for f in (p.root / "acp").glob("prompt-*.json")]
    labelers = [x for x in sent if "label one location" in x["prompt"]]
    assert len(labelers) >= 2 * k["batch_size"]
    assert all("# Open tasks" in x["prompt"] and "# Brief" in x["prompt"] for x in labelers)
    assert all("search and fetch the web" in x["prompt"] for x in labelers)
    assert all(x["mcp"] and not x["image"] for x in labelers)  # the unit server, no attachment
    judges = [x for x in sent if "You judge a map" in x["prompt"]]
    assert len(judges) == 2 and all(x["image"] and not x["mcp"] for x in judges)  # the sheet only
    assert all("You may search the web" in x["prompt"] for x in judges)
    assert not (it / "runs" / "judge" / "tools.jsonl").exists()  # no unit server, no tools
    m = Memory(p.root)
    st = m.state()
    memos = m.notes(st)
    assert len(memos) >= log[0]["label"]["notes"] >= 1
    assert sum(r.text.startswith("- fake note from") for r in memos) >= 1  # claimers too
    assert all(r.path for r in memos)  # every note names the view it applies to
    claims = [
        e
        for x in m.tasks(st=st)
        for e in x.events
        if e["op"] == "claim" and str(e["by"])[1:3] == "0_"  # iteration 0 jobs
    ]
    assert len(claims) == len(run_dirs)
    cv = json.loads((it / "cv.json").read_text())
    assert 0.3 <= cv["mean_confidence_factor"] <= 1.0
    jd = json.loads((it / "judge.json").read_text())
    assert len(jd["panels_meta"]) == 4 and jd["improve"]
    assert all(2 <= m_["zoom"] <= 3 and m_["path"] for m_ in jd["panels_meta"])
    assert len({m_["zoom"] for m_ in jd["panels_meta"]}) == 2  # both zoomed-in levels drawn
    views = m.of_kind("judge", st)
    heads = [x for x in views if x.path == ""]
    assert len(heads) == 2 and f"score {jd['score']}/10" in heads[0].text
    assert "improve: fake" in heads[0].text and heads[0].meta["score"] == jd["score"]
    at_views = [x for x in views if x.iteration == 0 and x.path]
    assert sorted(x.path for x in at_views) == sorted(m_["path"] for m_ in jd["panels_meta"])
    assert all(x.creator == "judge" and x.text.startswith("fake: speckle") for x in at_views)
    ex = [x for x in m.tasks(st=st) if x.kind == "explore"]
    assert len(ex) == 2 and ex[0].status == "done" and ex[0].creator == "JudgeSampler"
    assert ex[0].meta["found_by"] == ex[0].jobs[0] == ex[0].by == explorers[0]
    assert ex[0].unit is not None and {"x", "y"} <= set(ex[0].meta)
    assert ex[0].meta["predicted"] in p.pipeline.classes and "uncertainty" in ex[0].meta
    assert ex[0].events[-1]["text"].startswith("label: ") and ex[0].path.count("/") == 2
    assert ex[1].status == "open" and ex[1].iteration == 2  # posted by judge 1
    assert jd["tasks"] == [{"task": "fake: find water the map misses", "path": ""}]
    assert nx0["tasks"]["JudgeSampler"] == [ex[0].id] and all(
        "path" in m_ for m_ in jd["panels_meta"]
    )
    nx1 = json.loads((it1 / "next.json").read_text())
    assert ex[0].unit not in nx1["next_sites"]
    assert nx0["n_explore"] == 1 and nx0["min_sep_m"] == 140.0 and nx0["stop"] is False
    mistakes = [st[i] for i in nx0["tasks"]["MistakeSampler"]]
    verdicts = {}
    for x in mistakes:
        opening = next(h for h in x.history if h["kind"] == "review" and h["iteration"] == 1)
        assert opening["meta"]["label"] in p.pipeline.classes
        assert opening["meta"]["model"] != opening["meta"]["label"]
        (review,) = [e for e in x.events if e["op"] == "review" and str(e["by"]).startswith("j1_")]
        assert review["decision"] in ("correct", "defend") and review["by"] in reviewers
        verdicts[x.id] = review["decision"]
    # a defended job's new site may be reopened by the next batch, so read its first opening
    sims = [(x, h) for x in m.tasks(st=st) for h in x.history[:1] if h["meta"].get("mistake")]
    assert len(sims) == s1["refilled"]
    for x, h in sims:
        assert x.creator == h["by"] and h["status"] == "done" and h["meta"]["mistake"] in st
        assert verdicts[h["meta"]["mistake"]] == "defend"
        first = next(g for g in st[h["meta"]["mistake"]].history if g["kind"] == "review")
        assert first["meta"]["model"] in p.pipeline.classes
        assert not {"wrong", "predicted", "uncertainty"} & set(h["meta"])  # no map class shown
    labels, active = p.labels(), p.active_labels()
    for x in mistakes:  # a review never leaves its unit without a label
        assert x.unit in set(active["unit"])
        rows = labels[labels["unit"] == x.unit]
        fixed = rows[rows["iteration"] == 1]
        if verdicts[x.id] == "defend":
            assert fixed.empty and not rows["dropped"].any()
        else:  # replaced only by a different class
            old = rows[rows["iteration"] == 0]
            assert old["dropped"].all() == (not fixed.empty)
            assert fixed.empty or (fixed["label"].to_numpy() != old["label"].to_numpy()).all()
    fixes = [x for x in mistakes if verdicts[x.id] == "correct"]
    assert s1["corrected"] == sum(
        not labels[(labels["unit"] == x.unit) & (labels["iteration"] == 1)].empty for x in fixes
    )
