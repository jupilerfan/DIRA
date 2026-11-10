# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The spatial memory: replay, atomic claims, reopenings, queries, tools."""

import multiprocessing as mp
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from dira import memory
from dira.agents.runner import read_jsonl
from dira.core import place
from dira.memory import Memory
from dira.quadtree import lonlat_of

# a 640 m square region of 10 m labeled squares: depth 3
DS: Any = SimpleNamespace(
    name="world", crs="EPSG:32618", bounds=(400000.0, 4299360.0, 400640.0, 4300000.0)
)
CLASSES = ["water", "forest", "field", "built"]


def at(i: int) -> tuple[float, float]:
    return place(-76.0 - i / 1000, 38.5)


def _tasks(m: Memory, n: int, start=100, it=0) -> list[str]:
    return [m.add("label", "1/1/1", "system", it, at=at(start + i)) for i in range(n)]


def _tools(m: Memory, job="j0_00", bound=None, earlier=None):
    bound = [] if bound is None else bound
    inside = [lonlat_of(DS, 0.6, 0.1), lonlat_of(DS, 0.62, 0.12)]  # both in view "2/1"
    labels = lambda: (np.array(inside), np.array([0, 1]))  # noqa: E731
    return memory.tools(
        m,
        job,
        lambda lon, lat: bound.append((lon, lat)),
        ds=DS,
        unit_m=10.0,
        classes=CLASSES,
        labels=labels,
        earlier=earlier or (lambda lon, lat: []),
        iteration=0,
        locate=lambda rec, x, y: rec,
    )


def test_ids_are_padded_sequential_and_lines_regex_friendly(tmp_path):
    m = Memory(tmp_path)
    assert m.add("brief", "", "system", 0, "toy world") == "M0001"
    assert _tasks(m, 3) == ["M0002", "M0003", "M0004"]
    assert [x.id for x in m.tasks("open")] == ["M0002", "M0003", "M0004"]
    line = m.line(m.state()["M0002"])
    assert re.fullmatch(r"M0002 · label · lon: -76.10000 · lat: 38.50000 · path: 1/1/1", line)
    brief = m.brief()
    assert brief is not None and brief.status == "" and not brief.task
    with pytest.raises(ValueError, match="unknown kind"):
        m.add("thread", "", "system", 0)


def test_claim_is_atomic_under_threads(tmp_path):
    m = Memory(tmp_path)
    ids = _tasks(m, 8)

    def job(i):
        try:
            return m.claim(ids[i % 8], f"j0_{i:02d}").id
        except ValueError as e:
            assert "is not an open task" in str(e)
            return None

    with ThreadPoolExecutor(16) as ex:
        got = [g for g in ex.map(job, range(16)) if g]
    assert sorted(got) == ids  # eight winners, eight told the task is taken
    st = m.state()
    assert len({st[t].by for t in ids}) == 8 and m.tasks("open") == []


def _claim_once(args):
    root, tid, job = args
    try:
        Memory(root).claim(tid, job)
        return True
    except ValueError:
        return False


def test_claim_is_atomic_across_processes(tmp_path):
    m = Memory(tmp_path)
    (tid,) = _tasks(m, 1)
    ctx = mp.get_context("forkserver")
    with ctx.Pool(4) as pool:
        wins = pool.map(_claim_once, [(tmp_path, tid, f"j0_{i:02d}") for i in range(8)])
    assert sum(wins) == 1


def test_claim_gives_an_open_task_to_a_job_holding_none(tmp_path):
    m = Memory(tmp_path)
    a, c = _tasks(m, 2)
    rec = m.claim(a, "j0_00")
    assert rec.id == a and rec.status == "claimed" and rec.by == "j0_00" and rec.at == at(100)
    with pytest.raises(ValueError, match="is not an open task"):
        m.claim(a, "j0_01")
    with pytest.raises(ValueError, match="already holds a task"):
        m.claim(c, "j0_00")
    with pytest.raises(ValueError, match="is not an open task"):
        m.claim("M9999", "j0_01")
    m.claim(c, "j0_01")
    held = m.held("j0_00")
    assert held is not None and held.id == a
    assert m.claims() == {"j0_00": m.state()[a], "j0_01": m.state()[c]}
    assert m.place_of_jobs() == {"j0_00": at(100), "j0_01": at(101)}


def test_release_reopens_and_done_closes(tmp_path):
    m = Memory(tmp_path)
    (a,) = _tasks(m, 1)
    m.claim(a, "j0_00")
    m.release(a)
    assert [x.id for x in m.tasks("open")] == [a] and m.claims() == {}
    m.release(a)  # a no-op on an open task
    m.claim(a, "j0_01")
    m.done(a, "j0_01", "label: water (high).")
    rec = m.state()[a]
    assert rec.status == "done" and rec.events[-1]["op"] == "done"
    assert rec.jobs == ["j0_00", "j0_01"]
    assert m.claims() == {"j0_01": rec}  # j0_00 released it: no claim of its own
    with pytest.raises(ValueError, match="is not an open task"):
        m.claim(a, "j0_02")


def test_a_location_that_comes_back_reopens_its_record(tmp_path):
    m = Memory(tmp_path)
    (a,) = _tasks(m, 1)
    m.claim(a, "j0_00")
    m.done(a, "j0_00", "label: field (high).")
    m.reopen(a, 2, {"hint": "the map disagrees"})
    rec = m.state()[a]
    assert rec.status == "open" and rec.kind == "label" and rec.by is None and rec.iteration == 2
    assert [h["kind"] for h in rec.history] == ["label", "label"] and rec.jobs == ["j0_00"]
    assert rec.history[0]["meta"] == {} and rec.history[0]["status"] == "done"
    assert rec.history[0]["by"] == "j0_00" and rec.history[1]["meta"]["hint"] == "the map disagrees"
    assert [e["op"] for e in rec.events] == ["add", "claim", "done", "reopen"]  # the log stays
    assert m.line(rec).endswith("hint: the map disagrees · reopened: 1")
    assert m.by_place()[at(100)].id == a and m.tasks("open") == [rec]
    assert m.claims() == {"j0_00": rec}  # the earlier labeler keeps its claim on the place
    m.claim(a, "j2_00")
    assert m.state()[a].jobs == ["j0_00", "j2_00"] and set(m.claims()) == {"j0_00", "j2_00"}
    assert "earlier opening 1: label, iteration 0" in m.render(m.state()[a])


def test_at_walks_ancestors_and_descendants_and_skips_torn_lines(tmp_path):
    m = Memory(tmp_path)
    for path, text in (("", "whole rule"), ("2", "quadrant 2"), ("2/4", "leafy"), ("1", "other")):
        m.add("note", path, "j0_00", 0, text)
    m.add("note", "2/4/1", "j0_01", 1, "deep")
    with m.path.open("a") as f:
        f.write('{"op": "add", "id": "M0009", "kind": "note", "cre')  # torn last line
    assert [x.text for x in m.at("2/4")] == ["whole rule", "quadrant 2", "leafy", "deep"]
    assert [x.text for x in m.at("2")] == ["whole rule", "quadrant 2", "leafy", "deep"]
    assert [x.text for x in m.at("")] == ["whole rule", "other", "quadrant 2", "leafy", "deep"]
    assert [x.text for x in m.at("3")] == ["whole rule"]
    assert len(m.notes()) == 5 and m.live_places() == set()


def test_digest_shows_brief_census_the_jobs_task_and_capped_notes(tmp_path):
    m = Memory(tmp_path)
    m.add("brief", "", "system", 0, "# Area brief\n\ntoy world\n")
    ids = _tasks(m, 6)
    gid = m.add("label", "3", "Asker", 2, meta={"hint": "find the pond"})
    for i in range(32):
        m.add("note", "1" if i % 2 else "", f"j0_{i:02d}", 0, f"note {i}")
    m.claim(ids[1], "j0_00")
    earlier = {at(101): ["iteration 0: forest (high) green canopy"]}
    tools = _tools(m, earlier=lambda lon, lat: earlier.get(place(lon, lat), []))
    text = tools["read_memory"]()
    assert text.startswith("# Brief\n# Area brief") and "toy world" in text and "Judge" not in text
    assert "# Labels by zoom-2 view" in text and "2/1: 2 labels (water 1, forest 1)" in text
    section = text.split("# Your task", 1)[1].split("# Labels by zoom", 1)[0]
    path = m.state()[ids[1]].path
    assert section == (
        f"\n{ids[1]} · label · lon: -76.10100 · lat: 38.50000 · path: {path}\n"
        f'Your site: lon -76.10100, lat 38.50000. Your view: path "{path}".\n'
        "Earlier labels at your site, oldest first; decide from the imagery:\n"
        "iteration 0: forest (high) green canopy\n"
    )
    assert gid not in text and ids[0] not in text  # the other tasks are not this job's
    assert "# Notes (30, 2 older: `read_memory(path=...)` scopes them), shallowest first" in text
    shown = re.findall(r"· note (\d+)$", text, re.M)
    assert sorted(map(int, shown)) == list(range(2, 32))  # the 30 newest; 0 and 1 fell off
    scoped = tools["read_memory"](path="1")
    assert scoped.startswith('# 39 records at "1", above and inside')  # 1 brief, 32 notes, 6
    inside = re.findall(r"· note (\d+)$", scoped, re.M)
    assert sorted(map(int, inside)) == list(range(32))  # filed at "" (above) or at "1"
    assert "M0001 · brief" in scoped and ids[0] in scoped and gid not in scoped
    assert tools["read_memory"](kind="label", creator="Asker").count("\n") == 1
    assert tools["read_memory"](path="4", kind="label").endswith("none here")
    with pytest.raises(ToolError, match="kind must be one of"):
        tools["read_memory"](kind="thread")
    with pytest.raises(ToolError, match="no record"):
        tools["read_memory"](id="M9999")
    one = tools["read_memory"](id=ids[0])
    assert one.startswith(f"# {ids[0]} · label · path 1/1/1 · by system · open")
    m.done(ids[1], "j0_00", "label: forest (high).")
    assert "# Your task\nnone: you hold no task" in tools["read_memory"]()


def test_pin_places_the_jobs_region_task_and_binds_read(tmp_path):
    m = Memory(tmp_path)
    gid = m.add("label", "3", "Asker", 0, meta={"hint": "find the pond"})
    bound: list[tuple] = []
    pin = lambda rec, x, y: m.locate(rec.id, "j0_00", *at(7), "3/1/2", {"x": x, "y": y})  # noqa: E731
    tools = memory.tools(
        m,
        "j0_00",
        lambda lon, lat: bound.append((lon, lat)),
        ds=DS,
        unit_m=10.0,
        classes=CLASSES,
        labels=lambda: (np.zeros((0, 2)), np.array([], int)),
        earlier=lambda lon, lat: [],
        iteration=0,
        locate=pin,
    )
    with pytest.raises(ToolError, match="you hold no task"):
        tools["pin"](50.0, 50.0)
    m.claim(gid, "j0_00")
    assert "No site yet." in tools["read_memory"]() and "`pin` a spot" in tools["read_memory"]()
    out = tools["pin"](50.0, 50.0)
    assert out.startswith(f"pinned {gid}\n# {gid} · label · path 3/1/2") and bound == [at(7)]
    assert out.endswith('Your site: lon -76.00700, lat 38.50000. Your view: path "3/1/2".')
    with pytest.raises(ToolError, match="already sits"):
        m.locate(gid, "j0_00", *at(8), "3/1/2", {})


def test_a_user_edits_and_retracts_notes_without_moving_ids(tmp_path):
    m = Memory(tmp_path)
    keep = m.add("note", "2", "j0_00", 0, "marsh is dark")
    gone = m.add("note", "", "user", 0, "ignore the clouds")
    task = _tasks(m, 1)[0]
    m.edit(keep, "marsh is dark olive", "user")
    m.retract(gone)
    assert [x.text for x in m.notes()] == ["marsh is dark olive"]
    assert [x.id for x in m.at("")] == [keep, task]
    assert m.add("note", "", "user", 0, "new") == "M0004"
    tools = _tools(m)
    assert (
        "ignore the clouds" not in tools["read_memory"]() and "dark olive" in tools["read_memory"]()
    )
    with pytest.raises(ToolError, match="no record"):
        tools["read_memory"](id=gone)
    for bad in (gone, task, "M9999"):
        with pytest.raises(ValueError, match="no note"):
            m.retract(bad)
    with pytest.raises(ValueError, match="empty"):
        m.edit(keep, "  ")


def test_write_memory_validates_path_and_takes_any_length(tmp_path):
    m = Memory(tmp_path)
    tools = _tools(m, job="j2_03")
    assert tools["write_memory"]("marsh reads olive-brown", "2/2") == 'noted at "2/2"'
    assert tools["write_memory"]("whole-region rule", "") == 'noted at "whole"'
    assert tools["write_memory"](" ".join(["w"] * 500), "1") == 'noted at "1"'
    with pytest.raises(ToolError, match="quadrant digits"):
        tools["write_memory"]("bad", "7")
    with pytest.raises(ToolError, match="zoom 3 is the last"):
        tools["write_memory"]("too deep", "1/1/1/1")
    with pytest.raises(ToolError, match="empty"):
        tools["write_memory"]("  ", "1")
    rec = m.notes()[0]
    assert rec.creator == "j2_03" and rec.path == "2/2" and rec.iteration == 0
    rows = read_jsonl(m.path)
    assert rows[0]["op"] == "add" and rows[0]["creator"] == "j2_03" and "t" in rows[0]


def test_briefing_carries_the_brief_and_only_the_jobs_task(tmp_path):
    m = Memory(tmp_path)
    m.add("brief", "", "system", 0, "# Area brief\n\ntoy world\n")
    ids = _tasks(m, 6)
    m.add("note", "", "j0_00", 0, "note 0")
    m.claim(ids[2], "j1_00")
    text = "\n".join(memory.briefing(m, "j1_00", DS, lambda lon, lat: []))
    assert text.startswith(f"# Brief\n# Area brief\n\ntoy world\n# Your task\n{ids[2]} · label")
    assert "# Notes" not in text and "note 0" not in text
    assert [t for t in ids if t in text] == [ids[2]]
