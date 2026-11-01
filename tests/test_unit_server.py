# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A job's tools on the run's HTTP server: `read` bound by a claim plus the memory tools, through
the MCP client library."""

import asyncio
import base64
import uuid

from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from dira.agents import unit_http
from dira.agents.runner import read_jsonl
from dira.memory import Memory
from dira.project import LABELER_TOOLS
from tests.fixtures import is_red, png_array


def _job(project, run_dir) -> tuple[str, str]:
    """(url, token) of a job bound on the run's server, its log in `run_dir`."""
    srv = unit_http.server_for(project)
    token = uuid.uuid4().hex
    srv.bind(token, run_dir)
    return srv.url, token


def _call(spec, fn):
    url, token = spec

    async def go():
        async with create_mcp_http_client(headers={unit_http.HEADER: token}) as client:
            async with streamable_http_client(url, http_client=client) as streams:
                async with ClientSession(streams[0], streams[1]) as s:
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
    tid = Memory(synthetic_project.root).add("label", "", "system", 0, unit=2000)
    Memory(synthetic_project.root).pick([tid], run_dir.name)  # the job holds unit 2000
    env = _job(synthetic_project, run_dir)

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


def test_memory_tools_over_http(synthetic_project, tmp_path):
    p = synthetic_project
    m = Memory(p.root)
    t1, t2 = (m.add("label", "1/1/1", "system", 0, unit=u, meta={"tile": "r0c0"}) for u in (7, 9))
    ra, rb = tmp_path / "j0_00", tmp_path / "j0_01"
    ra.mkdir()
    rb.mkdir()
    env_a, env_b = (_job(p, d) for d in (ra, rb))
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


def test_a_job_without_tools_has_no_server(synthetic_project, tmp_path):
    job = synthetic_project.unit_job("which region?", tmp_path / "a0", {}, image=tmp_path / "v.png")
    assert job.tools == () and job.mcp is None


def test_a_labeler_reads_views_and_pins_a_region_task(synthetic_project, tmp_path):
    p = synthetic_project
    m = Memory(p.root)
    g1, g2 = (
        m.add("label", "", "Asker", 0, meta={"hint": x}) for x in ("find water", "find roofs")
    )
    ra, rb = tmp_path / "j0_00", tmp_path / "j0_01"
    ra.mkdir()
    rb.mkdir()
    env_a, env_b = (_job(p, d) for d in (ra, rb))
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
    assert f"# You hold {g1}; no location yet\nhint: find water" in memo
    assert "`read` with a `path` shows a view" in memo
    assert "2/2/2 · j0_00 · iteration 0 · bright bare patch" in memo
    scoped = _text(a["scoped"])
    # brief, two region tasks, note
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
    assert st[g1].path == "1/1/1" and st[g1].meta["hint"] == "find water"
    assert st[g1].meta["found_by"] == "j0_00" and st[g1].meta["x"] == 50.0
    assert st[g2].unit is None and len(m.notes()) == 1
    head = ["read", "claim_task", "read", "claim_task", "read", "write_memory"]
    head += ["read_memory", "read_memory", "read", "claim_task", "read", "claim_task"]
    assert _tools(ra)[:12] == head
    recs = read_jsonl(ra / "tools.jsonl")
    assert recs[0]["args"]["path"] == "" and not recs[0]["ok"] and recs[2]["n_images"] == 1
