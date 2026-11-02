# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The spatial memory: replay, atomic claims, ranked picks, reopenings, queries, tools."""

import multiprocessing as mp
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from dira import memory
from dira.agents.runner import read_jsonl
from dira.memory import Memory

DS = SimpleNamespace(side=64, valid=None, lonlat=lambda u: (-76.0 - u / 1000, 38.5))  # depth 3
CLASSES = ["water", "forest", "field", "built"]


def _tasks(m: Memory, n: int, start=100, it=0) -> list[str]:
    return [
        m.add("label", "1/1/1", "system", it, unit=start + i, meta={"tile": "r0c1"})
        for i in range(n)
    ]


def _tools(m: Memory, job="j0_00", bound=None, earlier=None):
    bound = [] if bound is None else bound
    labels = lambda: (np.array([100, 101]), np.array([0, 1]))  # noqa: E731
    return memory.tools(
        m,
        job,
        bound.append,
        ds=DS,
        classes=CLASSES,
        labels=labels,
        earlier=earlier or (lambda u: []),
        iteration=0,
        locate=lambda rec, x, y: rec,
    )


def test_ids_are_padded_sequential_and_lines_regex_friendly(tmp_path):
    m = Memory(tmp_path)
    assert m.add("brief", "", "system", 0, "toy world") == "M0001"
    assert _tasks(m, 3) == ["M0002", "M0003", "M0004"]
    assert [x.id for x in m.tasks("open")] == ["M0002", "M0003", "M0004"]
    line = m.line(m.state()["M0002"])
    assert re.fullmatch(r"M0002 · label · unit: 100 · tile: r0c1 · path: 1/1/1", line)
    brief = m.brief()
    assert brief is not None and brief.status == "" and not brief.task
    with pytest.raises(ValueError, match="unknown kind"):
        m.add("thread", "", "system", 0)


def test_pick_is_atomic_under_threads(tmp_path):
    m = Memory(tmp_path)
    ids = _tasks(m, 8)

    def job(i):
        try:
            return m.pick(ids[i % 3 :], f"j0_{i:02d}")[0].id
        except ToolError as e:
            assert "no open task" in str(e)
            return None

    with ThreadPoolExecutor(16) as ex:
        got = [g for g in ex.map(job, range(16)) if g]
    assert sorted(got) == ids  # eight winners, eight told nothing is open
    st = m.state()
    assert len({st[t].by for t in ids}) == 8 and m.tasks("open") == []


def _pick_once(args):
    root, tid, job = args
    try:
        Memory(root).pick([tid], job)
        return True
    except ToolError:
        return False


def test_pick_is_atomic_across_processes(tmp_path):
    m = Memory(tmp_path)
    (tid,) = _tasks(m, 1)
    ctx = mp.get_context("forkserver")
    with ctx.Pool(4) as pool:
        wins = pool.map(_pick_once, [(tmp_path, tid, f"j0_{i:02d}") for i in range(8)])
    assert sum(wins) == 1


def test_pick_grants_first_open_preference_then_falls_back(tmp_path):
    m = Memory(tmp_path)
    a, c, d = _tasks(m, 3)
    rec, note = m.pick([a, c], "j0_00")
    assert rec.id == a and note == "" and rec.unit == 100
    rec, note = m.pick([a, c, "M9999"], "j0_01")
    assert rec.id == c and note == f"{a} was taken"
    rec, note = m.pick([a, c], "j0_02")
    assert (
        rec.id == d
        and note
        == f"{a}, {c} were taken; none of your choices was open, so the first open task is yours"
    )
    rec, note = m.pick([a], "j0_02")
    assert rec.id == d and note == f"you already hold {d}"
    assert [e["op"] for e in m.state()[d].events] == ["add", "claim"]  # a re-pick records nothing
    with pytest.raises(ToolError, match="no open task"):
        m.pick([a], "j0_03")
    held = m.held("j0_00")
    assert held is not None and held.id == a
    assert m.claims() == {"j0_00": m.state()[a], "j0_01": m.state()[c], "j0_02": m.state()[d]}
    assert m.unit_of_jobs() == {"j0_00": 100, "j0_01": 101, "j0_02": 102}


def test_release_reopens_and_done_closes(tmp_path):
    m = Memory(tmp_path)
    (a,) = _tasks(m, 1)
    m.pick([a], "j0_00")
    m.release(a)
    assert [x.id for x in m.tasks("open")] == [a] and m.claims() == {}
    m.release(a)  # a no-op on an open task
    m.pick([a], "j0_01")
    m.done(a, "j0_01", "label: water (high).")
    rec = m.state()[a]
    assert rec.status == "done" and rec.events[-1]["op"] == "done"
    assert rec.jobs == ["j0_00", "j0_01"]
    assert m.claims() == {"j0_01": rec}  # j0_00 released it: no claim of its own
    with pytest.raises(ToolError, match="no open task"):
        m.pick([a], "j0_02")


def test_order_is_per_job_and_repeatable_with_region_tasks_last(tmp_path):
    m = Memory(tmp_path)
    ids = _tasks(m, 12)
    gid = m.add("label", "2/4", "Asker", 1, meta={"hint": "find water"})
    seen = {tuple(x.id for x in m.order(f"j0_{i:02d}")) for i in range(6)}
    assert len(seen) > 1 and all(o[-1] == gid and sorted(o[:-1]) == ids for o in seen)
    assert m.order("j0_00") == m.order("j0_00")


def test_a_location_that_comes_back_reopens_its_record(tmp_path):
    m = Memory(tmp_path)
    (a,) = _tasks(m, 1)
    m.pick([a], "j0_00")
    m.done(a, "j0_00", "label: field (high).")
    m.reopen(a, 2, {"tile": "r0c1", "hint": "the map disagrees"})
    rec = m.state()[a]
    assert rec.status == "open" and rec.kind == "label" and rec.by is None and rec.iteration == 2
    assert [h["kind"] for h in rec.history] == ["label", "label"] and rec.jobs == ["j0_00"]
    assert rec.history[0]["meta"] == {"tile": "r0c1"} and rec.history[0]["status"] == "done"
    assert rec.history[0]["by"] == "j0_00" and rec.history[1]["meta"]["hint"] == "the map disagrees"
    assert [e["op"] for e in rec.events] == ["add", "claim", "done", "reopen"]  # the log stays
    assert m.line(rec).endswith("hint: the map disagrees · reopened: 1")
    assert m.by_unit()[100].id == a and m.tasks("open") == [rec]
    assert m.claims() == {"j0_00": rec}  # the earlier labeler keeps its claim on the unit
    m.pick([a], "j2_00")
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
    assert len(m.notes()) == 5 and m.live_units() == set()


def test_digest_shows_brief_census_tasks_and_capped_notes(tmp_path):
    m = Memory(tmp_path)
    m.add("brief", "", "system", 0, "# Area brief\n\ntoy world\n")
    ids = _tasks(m, 6)
    gid = m.add("label", "3", "Asker", 2, meta={"hint": "find the pond"})
    for i in range(32):
        m.add("note", "1" if i % 2 else "", f"j0_{i:02d}", 0, f"note {i}")
    bound: list[int] = []
    earlier = {101: ["iteration 0: forest (high) green canopy"]}
    tools = _tools(m, bound=bound, earlier=lambda u: earlier.get(u, []))
    text = tools["read_memory"]()
    assert text.startswith("# Brief\n# Area brief") and "toy world" in text and "Judge" not in text
    assert "# Labels by zoom-2 view" in text and "2/1: 2 labels (water 1, forest 1)" in text
    section = text.split("# Open tasks (7)", 1)[1].split("# Labels by zoom", 1)[0]
    assert sorted(re.findall(r"^(M\d{4}) · ", section, re.M)) == sorted([*ids, gid])
    assert section.rstrip().endswith(f"{gid} · label · path: 3 · hint: find the pond")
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
    granted = tools["claim_task"]([ids[1], ids[0]])
    assert granted.startswith(f"granted {ids[1]}\n# {ids[1]} · label") and bound == [101]
    path = m.state()[ids[1]].path
    assert granted.endswith(
        f'Your site: unit 101, lon -76.10100, lat 38.50000. Your view: path "{path}".\n'
        "Earlier labels at your site, oldest first; decide from the imagery:\n"
        "iteration 0: forest (high) green canopy"
    )
    assert "[j0_00 claim" in granted
    assert f"# You hold {ids[1]}; `read` serves unit 101" in tools["read_memory"]()
    m.done(ids[1], "j0_00", "label: forest (high).")
    memo = tools["read_memory"]()
    assert "# You hold" not in memo and "# Open tasks (6)" in memo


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


def test_briefing_carries_the_brief_and_tasks_with_paths_in_the_jobs_order(tmp_path):
    m = Memory(tmp_path)
    m.add("brief", "", "system", 0, "# Area brief\n\ntoy world\n")
    ids = _tasks(m, 6)
    for i in range(3):
        m.add("note", "", f"j0_{i:02d}", 0, f"note {i}")
    a, b = ("\n".join(memory.briefing(m, j)) for j in ("j1_00", "j1_01"))
    for text in (a, b):
        assert text.startswith("# Brief\n# Area brief\n\ntoy world\n# Open tasks (6)")
        assert "# Notes" not in text and "# Labels by zoom" not in text and "note 0" not in text
        lines = text.split("# Open tasks (6)", 1)[1].strip().splitlines()[1:]
        assert sorted(re.findall(r"^(M\d{4}) · ", "\n".join(lines), re.M)) == sorted(ids)
        assert all(re.search(r" · path: \d(/\d)*$", ln) for ln in lines)
    assert a != b  # each job ranks from its own order
    assert "\n".join(memory.briefing(m, "j1_00")) == a  # a rerun sees the same
