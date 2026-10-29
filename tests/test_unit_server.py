# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The per-job server: `read` bound by a claim (or DIRA_UNIT) plus the memory tools."""

import asyncio
import base64
import json
import os
import re

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from dira.agents.runner import read_jsonl
from dira.memory import Memory
from dira.project import LABELER_TOOLS
from tests.fixtures import is_red, png_array
from tests.fixtures.synthetic_project import fabricate


def _call(spec, fn):
    async def go():
        params = StdioServerParameters(
            command=spec.command, args=list(spec.args), env=dict(os.environ)
        )
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return await fn(s)

    return asyncio.run(go())


def _text(res) -> str:
    return "\n".join(c.text for c in res.content if c.type == "text")


def _tools(run_dir) -> list[str]:
    return [r["tool"] for r in read_jsonl(run_dir / "tools.jsonl")]


def test_read_returns_caption_and_outlined_chip(synthetic_project, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = synthetic_project.unit_mcp(run_dir, unit=2000)

    lon, lat = synthetic_project.pipeline.dataset.center(2000)

    async def fn(s):
        tools = await s.list_tools()
        res = await s.call_tool("read", {"lon": lon, "lat": lat, "buffer": 25.0})
        return tools.tools, res

    tools, res = _call(env, fn)
    assert [t.name for t in tools] == list(LABELER_TOOLS)
    read = next(t for t in tools if t.name == "read")
    assert "path" in read.input_schema["properties"] and "path:" in str(read.description)
    assert not res.is_error
    texts = [c.text for c in res.content if c.type == "text"]
    imgs = [c for c in res.content if c.type == "image"]
    assert len(texts) == 1 and len(imgs) == 1
    assert "truth" not in texts[0].lower()
    arr = png_array(base64.b64decode(imgs[0].data))
    assert arr.shape == (448, 448, 3)
    assert is_red(arr).sum() > 40
    log = read_jsonl(run_dir / "tools.jsonl")
    assert log[-1]["tool"] == "read" and log[-1]["ok"] and log[-1]["n_images"] == 1
    assert "truth" not in json.dumps(env.args).lower()


def test_memory_tools_over_stdio(synthetic_project, tmp_path):
    p = synthetic_project
    m = Memory(p.root)
    t1, t2 = (m.add("label", "1/1/1", "system", 0, unit=u, meta={"tile": "r0c0"}) for u in (7, 9))
    ra, rb = tmp_path / "j0_00", tmp_path / "j0_01"
    ra.mkdir()
    rb.mkdir()
    env_a, env_b = (p.unit_mcp(d) for d in (ra, rb))
    assert "--unit" not in env_a.args
    lon, lat = p.pipeline.dataset.center(7)

    async def fa(s):
        early = await s.call_tool("read", {})  # no place: lon and lat are required
        idx = await s.call_tool("read_memory", {})
        c = await s.call_tool("claim_task", {"tasks": [t1]})
        rd = await s.call_tool("read", {"lon": lon, "lat": lat})
        return early, idx, c, rd

    early, idx, c, rd = _call(env_a, fa)
    assert early.is_error and "`claim_task`" in _text(early)
    assert f"\n{t1} · label · unit: 7 · tile: r0c0" in _text(idx)
    assert "claim with `claim_task`, ids in order of preference" in _text(idx)
    assert not c.is_error and "unit: 7" in _text(c) and not rd.is_error
    assert _text(c).startswith(f"granted {t1}\n# {t1} ")

    async def fb(s):
        bad = await s.call_tool("claim_task", {"tasks": [t1, t2]})
        ok = await s.call_tool("claim_task", {"tasks": [t2]})
        post = await s.call_tool(
            "write_memory", {"text": "- shadows are still canopy", "path": "1"}
        )
        long = await s.call_tool("write_memory", {"text": " ".join(["w"] * 200), "path": "1"})
        return bad, ok, post, long

    bad, ok, post, long = _call(env_b, fb)
    assert not bad.is_error and _text(bad).startswith(f"granted {t2}; {t1} was taken\n")
    assert not ok.is_error and _text(ok).startswith(f"granted {t2}; you already hold")
    assert not post.is_error and not long.is_error  # a note has no length limit
    st = m.state()
    assert st[t1].by == "j0_00" and st[t2].by == "j0_01"
    assert all("reason" not in e for e in st[t2].events if e["op"] == "claim")
    assert _text(post) == 'noted at "1"'
    memo = min(m.notes(), key=lambda x: x.id)
    assert memo.creator == "j0_01" and memo.text == "- shadows are still canopy"
    assert st[t1].jobs == ["j0_00"] and st[t2].jobs == ["j0_01"]
    assert _tools(ra) == ["read", "read_memory", "claim_task", "read"]
    assert not read_jsonl(ra / "tools.jsonl")[0]["ok"]


def test_judge_job_has_no_tools_and_no_server(synthetic_project, tmp_path):
    job = synthetic_project.unit_job(
        "score it", tmp_path / "judge", {}, image=tmp_path / "sheet.png"
    )
    assert job.tools == () and job.mcp is None


def test_review_moves_a_defender_to_the_fill_samplers_site_and_leaves_a_corrector_in_place(
    synthetic_project, tmp_path
):
    p = synthetic_project
    pipeline = p.pipeline
    df = fabricate(p, n_mistakes=2)
    units, labels = df["unit"].to_numpy(), df["label"].to_numpy()
    p.meta["iteration"] = 1
    p.save()
    spare = [int(u) for u in p.candidates() if u not in set(units)][:8]
    (p.it_dir(0) / "next.json").write_text(
        json.dumps({"spare": {"sampler": "UncertaintySampler", "units": spare}})
    )
    m = Memory(p.root)
    mistake = {"label": pipeline.classes[labels[0]], "model": pipeline.classes[(labels[0] + 1) % 4]}
    a = m.add("review", "1/1/1", "system", 1, unit=int(units[0]), meta=mistake)
    b = m.add("review", "1/1/1", "system", 1, unit=int(units[1]), meta=mistake)
    ra, rb = tmp_path / "j1_00", tmp_path / "j1_01"
    ra.mkdir()
    rb.mkdir()
    env_a, env_b = (p.unit_mcp(d) for d in (ra, rb))

    async def fa(s):
        out = {}
        out["early"] = await s.call_tool("review_mistake", {"decision": "defend", "reason": "x"})
        await s.call_tool("claim_task", {"tasks": [a]})
        out["bad"] = await s.call_tool("review_mistake", {"decision": "drop", "reason": "x"})
        out["ok"] = await s.call_tool("review_mistake", {"decision": "defend", "reason": "canopy"})
        out["again"] = await s.call_tool("review_mistake", {"decision": "correct", "reason": "x"})
        lon, lat = re.findall(r"lon: (-?[\d.]+) · lat: (-?[\d.]+)", _text(out["ok"]))[-1]
        out["read"] = await s.call_tool("read", {"lon": float(lon), "lat": float(lat)})
        return out

    o = _call(env_a, fa)
    assert o["early"].is_error and "claim a review task" in _text(o["early"])
    assert o["bad"].is_error and "correct or defend" in _text(o["bad"])
    text = _text(o["ok"])
    st = m.state()
    sim = m.claims(st)["j1_00"]  # the job's answer labels the fill sampler's site
    assert sim.kind == "label"
    head = f"{a}: defended; the label stays.\n# {sim.id} · label"
    assert not o["ok"].is_error and text.startswith(head)
    assert "Your location is now unit" in text and "map says" not in text
    assert o["again"].is_error and "claim a review task" in _text(o["again"])  # it is done
    assert not o["read"].is_error
    assert sim.status == "claimed" and sim.by == "j1_00" and sim.creator == "j1_00"
    assert sim.unit not in set(units) and sim.iteration == 1 and sim.meta["mistake"] == a
    assert sim.unit in spare  # the first free unit the sample step ranked past the batch
    assert st[a].status == "done" and st[a].meta["review"] == "defend"
    assert m.unit_of_jobs()["j1_00"] == sim.unit

    lon, lat = pipeline.dataset.center(int(units[1]))

    async def fb(s):
        await s.call_tool("claim_task", {"tasks": [b]})
        fix = await s.call_tool("review_mistake", {"decision": "correct", "reason": "a road"})
        rd = await s.call_tool("read", {"lon": lon, "lat": lat})
        return fix, rd

    fix, rd = _call(env_b, fb)
    assert not fix.is_error and _text(fix).startswith(f"{b}: to correct.")
    assert f"Your location is still unit {units[1]}" in _text(fix) and not rd.is_error
    st = m.state()
    assert st[b].status == "claimed" and st[b].meta["review"] == "correct" and st[b].by == "j1_01"
    review = "review_mistake"
    assert _tools(ra) == [review, "claim_task", review, review, review, "read"]


def test_explorer_reads_views_and_pins_an_explore_task_over_stdio(synthetic_project, tmp_path):
    p = synthetic_project
    m = Memory(p.root)
    g1, g2 = (
        m.add("explore", "", "judge", 0, x, meta={"view": None})
        for x in ("find water", "find roofs")
    )
    ra, rb = tmp_path / "j0_00", tmp_path / "j0_01"
    ra.mkdir()
    rb.mkdir()
    env_a, env_b = (p.unit_mcp(d) for d in (ra, rb))
    lon, lat = p.pipeline.dataset.center(260)

    async def fa(s):
        out = {}
        out["locked"] = await s.call_tool("read", {"path": ""})
        await s.call_tool("claim_task", {"tasks": [g1]})
        out["view"] = await s.call_tool("read", {"path": ""})
        out["half"] = await s.call_tool("claim_task", {"tasks": [g1], "x": 50.0})
        await s.call_tool("read", {"path": "2/2/2"})
        out["note"] = await s.call_tool(
            "write_memory", {"text": "bright bare patch", "path": "2/2/2"}
        )
        out["memo"] = await s.call_tool("read_memory", {})
        out["scoped"] = await s.call_tool("read_memory", {"path": "2/2"})
        out["leaf"] = await s.call_tool("read", {"path": "1/1/1"})
        out["pin"] = await s.call_tool("claim_task", {"tasks": [g1], "x": 50.0, "y": 50.0})
        out["chip"] = await s.call_tool("read", {"lon": lon, "lat": lat})
        out["again"] = await s.call_tool("claim_task", {"tasks": [g1], "x": 10.0, "y": 10.0})
        out["spot"] = await s.call_tool("read", {"path": "1/1/1", "x": 50.0, "y": 50.0})
        out["no_place"] = await s.call_tool("read", {})
        for _ in range(9):
            out["more"] = await s.call_tool("read", {"path": ""})
        out["over"] = await s.call_tool("read", {"path": ""})
        return out

    a = _call(env_a, fa)
    assert a["locked"].is_error and "claim a task first" in _text(a["locked"])
    view = a["view"]
    assert not view.is_error and [c.type for c in view.content] == ["text", "image"]
    assert _text(view).startswith("zoom 0 of 3") and "with this path and x and y" in _text(view)
    assert a["half"].is_error and "both x and y" in _text(a["half"])
    assert not a["note"].is_error and _text(a["note"]) == 'noted at "2/2/2"'
    memo = _text(a["memo"])
    assert f"# You hold {g1} (explore); no location yet\ntask: find water" in memo
    assert "`read` with a `path` shows a view" in memo
    assert "2/2/2 · j0_00 · iteration 0 · bright bare patch" in memo
    scoped = _text(a["scoped"])
    # brief, two explore tasks, note
    assert scoped.startswith('# 4 records at "2/2", above and inside')
    assert scoped.rstrip().endswith("2/2/2 · j0_00 · iteration 0 · bright bare patch")
    assert "zoom 3 of 3" in _text(a["leaf"])
    pin = _text(a["pin"])
    assert not a["pin"].is_error and pin.startswith(f"granted {g1}; you already hold")
    assert "unit: 260" in pin and "path 1/1/1" in pin and "found by: j0_00" in pin
    assert pin.endswith(
        f'Your site: unit 260, lon {lon:.5f}, lat {lat:.5f}. Your view: path "1/1/1".'
    )
    assert not a["chip"].is_error
    spot = _text(a["spot"])  # the centre of the leaf 1/1/1 is unit 260's corner: its site
    assert spot.startswith('x 50, y 50 of view "1/1/1" is lon ') and not a["spot"].is_error
    assert a["no_place"].is_error and "give a place, lon and lat, or a path" in _text(a["no_place"])
    assert a["again"].is_error and "already sits" in _text(a["again"])
    assert not a["more"].is_error and a["over"].is_error and "12 views" in _text(a["over"])

    async def fb(s):
        await s.call_tool("claim_task", {"tasks": [g2]})
        await s.call_tool("read", {"path": "1/1/1"})
        return await s.call_tool("claim_task", {"tasks": [g2], "x": 50.0, "y": 50.0})

    taken = _call(env_b, fb)
    assert taken.is_error and "already has task" in _text(taken)  # unit 260 is taken
    st = m.state()
    assert st[g1].status == "claimed" and st[g1].by == "j0_00" and st[g1].unit == 260
    assert st[g1].path == "1/1/1" and st[g1].text == "find water"
    assert st[g1].meta["found_by"] == "j0_00" and st[g1].meta["x"] == 50.0
    assert st[g2].unit is None and len(m.notes()) == 1
    head = ["read", "claim_task", "read", "claim_task", "read", "write_memory"]
    head += ["read_memory", "read_memory", "read", "claim_task", "read", "claim_task"]
    assert _tools(ra)[:12] == head
    recs = read_jsonl(ra / "tools.jsonl")
    assert recs[0]["args"]["path"] == "" and not recs[0]["ok"] and recs[2]["n_images"] == 1
