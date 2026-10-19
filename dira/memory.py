# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Spatial memory: one append-only memory.jsonl per project, replayed into records under a lock.

Every record has a quadtree `path`, a `kind`, a `creator` and an `iteration`: the brief (path "",
creator `system`), judge findings (one per view the judge saw, creator `judge`), notes agents
leave for the agents after them, and tasks that go open, claimed, done: `label` a unit, `review`
a unit's label, or `explore` an area; a task's creator is the sampler that posted it, and its
`iteration` is the one that labels it. A record
is its events: the `add`, every `reopen` (a unit that comes back as a task), `claim`, `release`,
`locate`, `review` and `done`; kind, meta, status and holder are read off them. Every write
replays the log under an exclusive lock, checks, then appends, so a claim is atomic across the
unit-server processes and the harness. The `read_memory`, `claim_task` and `write_memory`
tools are built here; the region views behind `read(path=...)`, the x/y pin of `claim_task` and
`review_mistake` (which need imagery, the map and the features) live in `dira.spatial`. A
`Memory` opened with `notes=False` renders and serves no notes and offers no `write_memory`;
with `history=False` task lines and records show no earlier labels, reasons or reviews (the
run's `[ablation]` switches; the log itself is never pruned).
"""

from __future__ import annotations

import fcntl
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from dira.quadtree import CENSUS_ZOOM, census, depth, join, parse

PATH = "memory.jsonl"
TASK_KINDS = ("label", "review", "explore")
# runs before Oct 2026 named a task after its sampler's purpose
OLD_KINDS = {
    **dict.fromkeys(("seed", "uncertain", "random", "similar"), "label"),
    "mistake": "review",
    "goal": "explore",
}
KINDS = ("brief", "judge", "note", *TASK_KINDS)
OPENINGS = ("add", "reopen")
OPS = (*OPENINGS, "claim", "release", "locate", "review", "done", "edit", "retract")
TOOLS = ("read_memory", "claim_task", "write_memory")
REVIEW_DECISIONS = ("correct", "defend")  # runs before Oct 2026 logged `drop` for a correction
MAX_PREFERENCES = 5
DIGEST_NOTES = 30  # newest notes shown by the plain `read_memory()` call
DIGEST_LINES = 60  # records shown by a scoped `read_memory(path=...)` call
REASON_CHARS = 120  # of an earlier labeler's reason on a mistake line
HISTORY_FIELDS = ("labeler_reason", "review", "mistake")  # what `history=False` keeps off lines
FIELDS = (
    ("unit", "unit: {}"),
    ("tile", "tile: {}"),
    ("path", "path: {}"),
    ("lon", "lon: {:.5f}"),
    ("lat", "lat: {:.5f}"),
    ("view", "view: {}"),
    ("found_by", "found by: {}"),
    ("task", "task: {}"),
    ("predicted", "predicted: {}"),
    ("uncertainty", "uncertainty: {:.2f}"),
    ("label", "label: {}"),
    ("model", "model says: {}"),
    ("oof_confidence", "model confidence: {:.2f}"),
    ("labeler_reason", "earlier reason: {}"),
    ("mistake", "from: {}"),
    ("review", "review: {}"),
)


def _opening(span: list[dict]) -> dict:
    """One opening as `history` reports it: its fields plus the status, holder and meta it
    reached before the next reopening. `span` starts at the opening event."""
    ev = span[0]
    status = "open" if ev["kind"] in TASK_KINDS else ""
    by, meta = None, dict(ev.get("meta") or {})
    for e in span[1:]:
        if e["op"] in OPENINGS:
            break
        if e["op"] == "claim":
            status, by = "claimed", e["by"]
        elif e["op"] == "release":
            status, by = "open", None
        elif e["op"] == "done":
            status, by = "done", e["by"]
        elif e["op"] == "locate":
            meta |= e.get("meta") or {}
        elif e["op"] == "review":
            meta |= {"review": e["decision"], "reviewer": e["by"]}
    fields = {"kind": ev["kind"], "iteration": int(ev["iteration"]), "n": ev["n"]}
    return fields | {"status": status, "by": by, "meta": meta}


@dataclass
class Record:
    id: str
    path: str
    creator: str
    text: str = ""
    unit: int | None = None
    events: list[dict] = field(default_factory=list)  # every op on the record, in log order
    retracted: bool = False  # withdrawn by the user: kept for its id, hidden from every query

    @property
    def history(self) -> list[dict]:
        """The openings (the `add` and every `reopen`), each with the state it reached."""
        ev = self.events
        return [_opening(ev[i:]) for i, e in enumerate(ev) if e["op"] in OPENINGS]

    @property
    def current(self) -> dict:
        return self.history[-1]

    @property
    def kind(self) -> str:
        return self.current["kind"]

    @property
    def iteration(self) -> int:
        return self.current["iteration"]

    @property
    def meta(self) -> dict:
        return self.current["meta"]

    @property
    def status(self) -> str:
        return self.current["status"]

    @property
    def by(self) -> str | None:
        return self.current["by"]

    @property
    def task(self) -> bool:
        return self.kind in TASK_KINDS

    @property
    def jobs(self) -> list[str]:
        return [e["by"] for e in self.events if e["op"] == "claim"]


def _apply(st: dict[str, Record], r: dict, n: int) -> None:
    ev = {k: v for k, v in r.items() if k != "id"} | {"n": n}
    if r["op"] == "add":
        rec = Record(r["id"], r.get("path") or "", r["creator"], r.get("text") or "", r.get("unit"))
        st[r["id"]] = rec
    else:
        rec = st[r["id"]]
        if r["op"] == "locate":
            rec.unit, rec.path = int(r["unit"]), r.get("path") or rec.path
        elif r["op"] in ("reopen", "edit") and r.get("text"):
            rec.text = r["text"]
        elif r["op"] == "retract":
            rec.retracted = True
    rec.events.append(ev)


def _upgrade(r: dict) -> dict:
    """A log line in today's vocabulary: older runs named tasks `seed`, `uncertain`, `mistake`,
    `goal` and the like (`OLD_KINDS`), and before Oct 2026 a site named its `cell` or `block`
    number, which is not a tile id: dropped."""
    if r.get("kind") in OLD_KINDS:
        r["kind"] = OLD_KINDS[r["kind"]]
    if isinstance(r.get("meta"), dict):
        r["meta"].pop("cell", None)
        r["meta"].pop("block", None)
    return r


def _replay(text: str) -> tuple[dict[str, Record], int]:
    st: dict[str, Record] = {}
    n = 0
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line
        if isinstance(r, dict) and r.get("op") in OPS:
            n += 1
            _apply(st, _upgrade(r), n)
    return st, n


def replay(text: str) -> dict[str, Record]:
    return _replay(text)[0]


def shallowest(recs: list[Record]) -> list[Record]:
    return sorted(recs, key=lambda x: (len(p := parse(x.path)), p, x.id))


def path_of(path, n: int) -> tuple[int, ...]:
    """A tool's `path` argument as quadrant digits, or a ToolError; `n` is the last zoom."""
    try:
        q = parse(path)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    if len(q) > n:
        raise ToolError(f"path has {len(q)} digits; zoom {n} is the last")
    return q


class Memory:
    def __init__(self, root: Path, *, notes: bool = True, history: bool = True):
        self.path = Path(root) / PATH
        self.notes_on = bool(notes)  # notes are served, and `write_memory` offered
        self.history_on = bool(history)  # earlier labels, reasons and reviews are shown

    def state(self) -> dict[str, Record]:
        if not self.path.exists():
            return {}
        with self.path.open("r") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return replay(f.read())

    def _mutate(
        self, fn: Callable[[dict[str, Record]], list[dict]]
    ) -> tuple[dict[str, Record], list[dict]]:
        """Replay under the lock, append what `fn(state)` returns; the state and the records."""
        written = []
        with self.path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            st, n = _replay(f.read())
            for r in fn(st):
                r = {"t": round(time.time(), 3)} | r
                f.write(json.dumps(r) + "\n")
                n += 1
                _apply(st, r, n)
                written.append(r)
            f.flush()
        return st, written

    # ---- harness side
    @staticmethod
    def _add(st, kind, path, creator, iteration, text, unit, meta) -> dict:
        kind = OLD_KINDS.get(kind, kind)  # callers written for the old task names still post
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        rec = {"op": "add", "id": f"M{len(st) + 1:04d}", "kind": kind, "path": path}
        rec |= {"creator": creator, "iteration": int(iteration), "text": text or ""}
        return rec | {"unit": None if unit is None else int(unit), "meta": meta or {}}

    def add(
        self,
        kind: str,
        path: str,
        creator: str,
        iteration: int,
        text: str = "",
        unit: int | None = None,
        meta: dict | None = None,
    ) -> str:
        """A record; for a task, `iteration` is the one that labels it."""
        _, written = self._mutate(
            lambda st: [self._add(st, kind, path, creator, iteration, text, unit, meta)]
        )
        return written[0]["id"]

    def add_answered(
        self, tasks: list[tuple[str, int, dict, str]], by: str, kind: str, iteration: int
    ) -> list[str]:
        """Tasks `(path, unit, meta, answer)` posted, claimed and done by `by` in one write: the
        labels a run carries over from another."""

        def go(st):
            out = []
            for i, (path, unit, meta, text) in enumerate(tasks):
                rec = self._add(st, kind, path, by, iteration, "", unit, meta)
                rec["id"] = tid = f"M{len(st) + 1 + i:04d}"  # st grows only after go returns
                out += [rec, {"op": "claim", "id": tid, "by": by}]
                out.append({"op": "done", "id": tid, "by": by, "text": text})
            return out

        _, written = self._mutate(go)
        return [r["id"] for r in written if r["op"] == "add"]

    def reopen(self, id: str, kind: str, iteration: int, meta: dict, text: str = "") -> None:
        kind = OLD_KINDS.get(kind, kind)
        rec = {"op": "reopen", "id": id, "kind": kind, "iteration": int(iteration)}
        self._mutate(lambda st: [rec | {"meta": meta or {}, "text": text}])

    def done(self, id: str, by: str, text: str = "") -> None:
        self._mutate(lambda st: [{"op": "done", "id": id, "by": by, "text": text}])

    def release(self, id: str) -> None:
        def go(st):
            return [{"op": "release", "id": id}] if st[id].status == "claimed" else []

        self._mutate(go)

    def edit(self, id: str, text: str, by: str = "user") -> None:
        """New wording for a note; ids never move, so the old text stays in the log."""
        text = text.strip()
        if not text:
            raise ValueError("empty note")
        self._mutate(
            lambda st: [{"op": "edit", "id": self._note(st, id).id, "by": by, "text": text}]
        )

    def retract(self, id: str, by: str = "user") -> None:
        """Withdraw a note: gone from every query, the prompts and carry-over."""
        self._mutate(lambda st: [{"op": "retract", "id": self._note(st, id).id, "by": by}])

    @staticmethod
    def _note(st: dict[str, Record], id: str) -> Record:
        rec = st.get(id)
        if rec is None or rec.retracted or rec.kind != "note":
            raise ValueError(f"no note {id}")
        return rec

    # ---- queries
    def records(self, st: dict[str, Record] | None = None) -> list[Record]:
        return [x for x in (self.state() if st is None else st).values() if not x.retracted]

    def tasks(self, *status: str, st: dict[str, Record] | None = None) -> list[Record]:
        return [x for x in self.records(st) if x.task and (not status or x.status in status)]

    def of_kind(self, kind: str, st: dict[str, Record] | None = None) -> list[Record]:
        return [x for x in self.records(st) if x.kind == kind]

    def notes(self, st: dict[str, Record] | None = None) -> list[Record]:
        return self.of_kind("note", st)

    def brief(self, st: dict[str, Record] | None = None) -> Record | None:
        """The latest brief: `set_brief` replaces it mid-run for the next iteration's prompts."""
        recs = self.of_kind("brief", st)
        return recs[-1] if recs else None

    def set_brief(self, text: str, creator: str = "user", iteration: int = 0) -> str:
        return self.add("brief", "", creator, iteration, text)

    def judge_latest(self, st: dict[str, Record] | None = None) -> list[Record]:
        """The judge records of the latest iteration that has any, summary (path "") first."""
        recs = self.of_kind("judge", st)
        if not recs:
            return []
        t = max(x.iteration for x in recs)
        return sorted((x for x in recs if x.iteration == t), key=lambda x: (x.path != "", x.id))

    def at(self, path, st: dict[str, Record] | None = None) -> list[Record]:
        """Records at `path`, at a view enclosing it, or inside it; shallowest first."""
        q = parse(path)
        recs = self.records(st)
        return shallowest([x for x in recs if (p := parse(x.path))[: len(q)] == q[: len(p)]])

    def by_unit(self, st: dict[str, Record] | None = None) -> dict[int, Record]:
        return {int(x.unit): x for x in self.records(st) if x.task and x.unit is not None}

    def live_units(self, st: dict[str, Record] | None = None) -> set[int]:
        """Units with an open or claimed task."""
        return {int(x.unit) for x in self.tasks("open", "claimed", st=st) if x.unit is not None}

    def held(self, job: str, st: dict[str, Record] | None = None) -> Record | None:
        return next((x for x in self.tasks("claimed", st=st) if x.by == job), None)

    def claims(self, st: dict[str, Record] | None = None) -> dict[str, Record]:
        """Job id to the task it claimed last, unless that claim was released (a failed job); a
        later reopening of the task for another iteration does not undo it."""
        best: dict[str, tuple[int, Record]] = {}
        for rec in self.tasks(st=st):
            stands: dict[str, int] = {}
            holder = None
            for e in rec.events:
                if e["op"] == "claim":
                    holder = e["by"]
                    stands[holder] = e["n"]
                elif e["op"] == "release" and holder is not None:
                    stands.pop(holder, None)
                    holder = None
            for job, n in stands.items():
                if n > best.get(job, (-1, rec))[0]:
                    best[job] = (n, rec)
        return {job: rec for job, (_, rec) in sorted(best.items())}

    def unit_of_jobs(self, st: dict[str, Record] | None = None) -> dict[str, int]:
        return {j: int(x.unit) for j, x in self.claims(st).items() if x.unit is not None}

    def order(self, job: str, st: dict[str, Record] | None = None) -> list[Record]:
        """The open tasks as one job sees them: shuffled by job id (concurrent jobs rank from
        different orders, a rerun sees the same), explore tasks last."""
        open_ = self.tasks("open", st=st)
        random.Random(job).shuffle(open_)  # nosec B311
        return sorted(open_, key=lambda x: x.kind == "explore")

    # ---- agent side
    def pick(self, tasks: list[str] | None, by: str) -> tuple[Record, str]:
        """Grant the first open task of `tasks` (ids in order of preference); with none of them
        open, the first of the job's own order. One claim turn always lands a task."""
        wanted = list(dict.fromkeys(str(t).strip() for t in tasks or []))[:MAX_PREFERENCES]

        def go(st):
            if self.held(by, st) is not None:
                return []
            open_ids = {x.id for x in self.tasks("open", st=st)}
            tid = next((t for t in wanted if t in open_ids), None)
            if tid is None:
                order = self.order(by, st)
                if not order:
                    taken = [t for t in wanted if t in st]
                    raise ToolError(f"no open task: {', '.join(taken) or 'none listed'} taken")
                tid = order[0].id
            return [{"op": "claim", "id": tid, "by": by}]

        st, written = self._mutate(go)
        mine = self.held(by, st)
        if mine is None:
            raise ToolError(f"{by} holds nothing after claiming")  # never: go() claimed or held
        if not written:
            return mine, f"you already hold {mine.id}"
        before = wanted[: wanted.index(mine.id)] if mine.id in wanted else wanted
        taken = [t for t in before if t in st]
        note = f"{', '.join(taken)} {'was' if len(taken) == 1 else 'were'} taken" if taken else ""
        if mine.id not in wanted:
            fallback = "none of your choices was open, so the first open task is yours"
            note = f"{note}; {fallback}" if note else fallback
        return mine, note

    def locate(self, id: str, by: str, unit: int, path: str, meta: dict) -> Record:
        def go(st):
            rec = st.get(id)
            if rec is None or rec.status != "claimed" or rec.by != by:
                raise ToolError(f"{id} is not a task you hold")
            if rec.unit is not None:
                raise ToolError(f"{id} already sits at unit {rec.unit}")
            other = self.by_unit(st).get(int(unit))
            if other is not None:
                raise ToolError(f"unit {unit} already has task {other.id}; look elsewhere")
            return [{"op": "locate", "id": id, "unit": int(unit), "path": path, "meta": meta}]

        return self._mutate(go)[0][id]

    def review(
        self,
        id: str,
        by: str,
        decision: str,
        reason: str,
        refill: Callable[[dict[str, Record]], tuple[str, int, str, dict] | None] | None = None,
    ) -> tuple[Record, Record | None]:
        """Record a mistake verdict. `defend` closes the mistake and, when `refill(state)` names
        a free unit, opens a task of its kind there claimed by the same job, all under one lock;
        `correct` only records the verdict (the harness applies the job's answer after the
        iteration)."""
        why = " ".join(reason.split())
        if decision not in REVIEW_DECISIONS:
            raise ToolError("decision must be correct or defend")
        if not why:
            raise ToolError("say why (reason)")

        def go(st):
            rec = st.get(id)
            if rec is None or rec.status != "claimed" or rec.by != by or rec.kind != "review":
                raise ToolError(f"{id} is not a review task you hold")
            if rec.meta.get("review"):
                raise ToolError(f"{id} is already reviewed: {rec.meta['review']}")
            ev = {"op": "review", "id": id, "by": by, "decision": decision, "reason": why}
            if decision == "correct":
                return [ev]
            found = refill(st) if refill is not None else None
            done = {"op": "done", "id": id, "by": by, "text": f"defend: {why}"}
            if found is None:
                return [ev, done]
            kind, unit, path, meta = found
            meta = meta | {"mistake": id}
            new = self._add(st, kind, path, by, rec.iteration, "", unit, meta)
            claim = {"op": "claim", "id": new["id"], "by": by, "reason": f"after defending {id}"}
            return [ev | {"next": new["id"]}, done, new, claim]

        st, written = self._mutate(go)
        new = next((w for w in written if w["op"] == "add"), None)
        return st[id], st[new["id"]] if new else None

    # ---- rendering
    def fields(self, rec: Record) -> list[tuple[str, str]]:
        meta = {"unit": rec.unit, "path": rec.path or "whole"} | rec.meta
        if rec.kind == "explore":
            meta["task"] = rec.text
        if not self.history_on:
            for k in HISTORY_FIELDS:
                meta.pop(k, None)
        if meta.get("labeler_reason"):
            meta["labeler_reason"] = str(meta["labeler_reason"])[:REASON_CHARS]
        have = [(k, fmt) for k, fmt in FIELDS if meta.get(k) is not None]
        pairs = [fmt.format(meta[k]).partition(": ") for k, fmt in have]
        return [(label, value) for label, _, value in pairs]

    def line(self, rec: Record) -> str:
        if not rec.task:
            return f"{rec.path or 'whole'} · {rec.creator} · iteration {rec.iteration} · {rec.text}"
        bits = [rec.id, rec.kind] + [f"{k}: {v}" for k, v in self.fields(rec)]
        reopened = len(rec.history) - 1
        if reopened and self.history_on:
            bits.append(f"reopened: {reopened}")
        return " · ".join(bits)

    def render(self, rec: Record) -> str:
        head = f"# {rec.id} · {rec.kind} · path {rec.path or 'whole'} · by {rec.creator}"
        if rec.task:
            head += f" · {rec.status}" + (f" by {rec.by}" if rec.by else "")
        lines = [head, self.line(rec) if rec.task else rec.text]
        if not self.history_on:
            return "\n".join(lines)
        for k, h in enumerate(rec.history[:-1]):
            lines.append(f"earlier opening {k + 1}: {h['kind']}, iteration {h['iteration']}")
        for e in rec.events:
            if e["op"] in OPENINGS:
                continue
            when = time.strftime("%H:%M", time.localtime(e["t"]))
            what = e.get("reason") or e.get("text") or ""
            if e["op"] == "review":
                what = f"{e['decision']}: {what}"
            lines.append(f"[{e.get('by')} {e['op']} {when}] {what}")
        return "\n".join(lines)


def briefing(mem: Memory, job: str, st: dict[str, Record] | None = None) -> list[str]:
    """What a labeler's prompt carries and the digest refreshes: the brief, the latest judge
    findings and the open tasks in this job's order."""
    st = mem.state() if st is None else st
    brief = mem.brief(st)
    out = ["# Brief", (brief.text.strip() if brief else "No brief: work from the imagery.")]
    judge = mem.judge_latest(st)
    if judge:
        head, views = judge[0], judge[1:]
        out.append(f"# Judge, iteration {head.iteration}: {head.text}")
        out += [f'view "{x.path}": {x.text}' for x in views]
    else:
        out.append("# Judge: no verdict yet")
    open_ = mem.order(job, st)
    out.append(f"# Open tasks ({len(open_)}); claim with `claim_task`, ids in order of preference")
    return out + [mem.line(x) for x in open_]


def tools(
    mem: Memory,
    job: str,
    bind: Callable[[int], None],
    *,
    ds,
    classes: list[str],
    labels: Callable[[], tuple],
    iteration: int,
    locate: Callable[[Record, float | None, float | None], Record],
) -> dict[str, Callable]:
    """The memory tools of one job. `locate(record, x, y)` pins a held explore task at a spot of the
    latest view the job read (`dira.spatial.Explorer.locate`). A memory with notes off gets no
    `write_memory` and serves no note; with history off, no finished task."""
    n = depth(int(ds.side))

    def visible(recs: list[Record]) -> list[Record]:
        if not mem.notes_on:
            recs = [x for x in recs if x.kind != "note"]
        if not mem.history_on:
            recs = [x for x in recs if not (x.task and x.status == "done")]
        return recs

    def digest(st: dict[str, Record]) -> str:
        """The plain `read_memory()` reply: the prompt's briefing refreshed, plus the label
        census, the held task and the newest notes."""
        out = briefing(mem, job, st)
        units, codes = labels()
        out.append(f"# Labels by zoom-{CENSUS_ZOOM} view (paths of {CENSUS_ZOOM} digits)")
        out += census(ds, units, codes, classes)
        held = mem.held(job, st)
        if held is not None:
            where = (
                f"`read` serves unit {held.unit}" if held.unit is not None else "no location yet"
            )
            out.append(f"# You hold {held.id} ({held.kind}); {where}")
            if held.kind == "explore":
                out.append(f"task: {held.text}")
                if held.meta.get("view"):
                    out.append(f'The judge pointed at view "{held.meta["view"]}"; start there.')
                if held.unit is None:
                    out.append(
                        "`read` with a `path` shows a view of the region; `claim_task` with `x` "
                        "and `y`, percent of the latest view, pins your location."
                    )
        if not mem.notes_on:
            return "\n".join(out)
        notes = mem.notes(st)
        newest = sorted(notes, key=lambda x: x.id)[-DIGEST_NOTES:]
        older = len(notes) - len(newest)
        tail = f", {older} older: `read_memory(path=...)` scopes them" if older else ""
        out.append(f"# Notes ({len(newest)}{tail}), shallowest first")
        out += [mem.line(x) for x in shallowest(newest)] or ["none yet: you are the first to write"]
        return "\n".join(out)

    kinds = tuple(k for k in KINDS if k != "note" or mem.notes_on)

    def read_memory(
        path: str | None = None,
        kind: str | None = None,
        creator: str | None = None,
        id: str | None = None,
    ) -> str:
        st = mem.state()
        if id is not None:
            if id not in st or st[id].retracted or not visible([st[id]]):
                raise ToolError(f"no record {id}")
            return mem.render(st[id])
        if path is None and kind is None and creator is None:
            return digest(st)
        if kind is not None and kind not in kinds:
            raise ToolError(f"kind must be one of {', '.join(kinds)}")
        if path is not None:
            q = join(path_of(path, n))
            recs, where = mem.at(q, st), f'at "{q or "whole"}", above and inside'
        else:
            recs, where = shallowest(mem.records(st)), "everywhere"
        recs = visible(recs)
        recs = [x for x in recs if kind in (None, x.kind) and creator in (None, x.creator)]
        out = [f"# {len(recs)} records {where}, shallowest first"]
        shown = recs[:DIGEST_LINES]
        out += [mem.line(x) if x.task else f"{x.id} · {x.kind} · {mem.line(x)}" for x in shown]
        if len(recs) > len(shown):
            out.append(f"+{len(recs) - len(shown)} more: a longer path or a kind narrows it")
        return "\n".join(out) if len(out) > 1 else out[0] + "\nnone here"

    notes_doc = " and the newest notes" if mem.notes_on else ""
    what = "notes, judge findings, tasks" if mem.notes_on else "judge findings, tasks"
    tail = " in full with its history" if mem.history_on else ""
    read_memory.__doc__ = (
        "The shared spatial memory, for when your prompt is not enough. Plain: the prompt's "
        "brief, judge findings and open tasks refreshed, plus the labels each zoom-2 view holds"
        f"{notes_doc}. `path`: every record at that view, above it and inside it ({what}). "
        f"`kind` ({', '.join(kinds)}) and `creator` (system, judge, a sampler or a job id) "
        f"filter. `id`: one record{tail}."
    )

    def claim_task(
        tasks: list[str] | None = None, x: float | None = None, y: float | None = None
    ) -> str:
        """Claim one task: up to five open task ids in order of preference. The first still open
        is yours; if all are taken, the first open task is. The reply names the granted task, the
        lon and lat of its site and its view path: `read` the site at that lon and lat, or the
        view with that path. An explore task has no site: move through views with `read` and a
        `path`, then call again with `x` and `y`, percent from the left and top of the latest
        view (the task's view before any), to pin your site there; the reply gives its lon and
        lat."""
        rec, note = mem.pick(tasks, job)
        if x is not None or y is not None:
            rec = locate(rec, x, y)
        if rec.unit is not None:
            bind(int(rec.unit))
        head = f"granted {rec.id}" + (f"; {note}" if note else "")
        return head + "\n" + mem.render(rec) + "\n" + where(rec)

    def where(rec: Record) -> str:
        view = f'path "{rec.path}"' if rec.path else 'path "" (the whole region)'
        ll = ds.lonlat(int(rec.unit)) if rec.unit is not None else None
        if rec.unit is None:
            return f"No site yet. Your view: {view}; `read` it, then pin a spot with x and y."
        if ll is None:
            return f"Your site: unit {rec.unit}. Your view: {view}."
        return f"Your site: unit {rec.unit}, lon {ll[0]:.5f}, lat {ll[1]:.5f}. Your view: {view}."

    def write_memory(text: str, path: str) -> str:
        """Leave a note for the agents after you: a rule, a test or a view that helps them label
        other locations. `path` is the view it applies to (quadrant digits joined by "/", "" for
        the whole region); agents reading that view or above see it."""
        path = join(path_of(path, n))
        words = text.split()
        if not words:
            raise ToolError("empty note")
        mem.add("note", path, job, iteration, " ".join(words))
        return f'noted at "{path or "whole"}"'

    out = {"read_memory": read_memory, "claim_task": claim_task}
    if mem.notes_on:
        out["write_memory"] = write_memory
    return out
