# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Spatial memory: one append-only memory.jsonl per run, replayed into records under a lock.

Every record has a quadtree `path`, a `kind`, a `creator` and an `iteration`: the brief (path
"", creator `system`), notes agents leave for the agents after them, and `label` tasks that go
open, claimed, done: at a place (WGS84 lon and lat), or in a region where the labeler pins a
place. A task's creator is the sampler that posted it, and its `iteration` is the one that
labels it. A record is its events: the `add`, every `reopen` (a place that comes back as a
task), `claim`, `release`, `locate` and `done`; kind, meta, status and holder are read off them.
Every write replays the log under an exclusive lock, checks, then appends, so a write is atomic
across the tool server's threads and the harness. The harness claims each task for the job it
starts. The `read_memory`, `pin` and `write_memory` tools are built here; the region views
behind `read(path=...)` and the x/y pin of `pin` live in `dira.spatial`.
"""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from dira.dataset import place
from dira.quadtree import CENSUS_ZOOM, census, depth, join, parse

PATH = "memory.jsonl"
TASK = "label"
KINDS = ("brief", "note", TASK)
OPENINGS = ("add", "reopen")
OPS = (*OPENINGS, "claim", "release", "locate", "done", "edit", "retract")
TOOLS = ("read_memory", "pin", "write_memory")
DIGEST_NOTES = 30  # newest notes shown by the plain `read_memory()` call
DIGEST_LINES = 60  # records shown by a scoped `read_memory(path=...)` call
REASON_CHARS = 160  # of an earlier label's reason
FIELDS = (
    ("lon", "lon: {:.5f}"),
    ("lat", "lat: {:.5f}"),
    ("path", "path: {}"),
    ("found_by", "found by: {}"),
    ("hint", "hint: {}"),
)


def _opening(span: list[dict]) -> dict:
    """One opening as `history` reports it: its fields plus the status, holder and meta it
    reached before the next reopening. `span` starts at the opening event."""
    ev = span[0]
    status = "open" if ev["kind"] == TASK else ""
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
    fields = {"kind": ev["kind"], "iteration": int(ev["iteration"]), "n": ev["n"]}
    return fields | {"status": status, "by": by, "meta": meta}


@dataclass
class Record:
    id: str
    path: str
    creator: str
    text: str = ""
    lon: float | None = None
    lat: float | None = None
    events: list[dict] = field(default_factory=list)  # every op on the record, in log order
    retracted: bool = False  # withdrawn by the user: kept for its id, hidden from every query

    @property
    def at(self) -> tuple[float, float] | None:
        """The task's place, or None for a region task not pinned yet."""
        return None if self.lon is None or self.lat is None else (self.lon, self.lat)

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
        return self.kind == TASK

    @property
    def jobs(self) -> list[str]:
        return [e["by"] for e in self.events if e["op"] == "claim"]


def _apply(st: dict[str, Record], r: dict, n: int) -> None:
    ev = {k: v for k, v in r.items() if k != "id"} | {"n": n}
    if r["op"] == "add":
        rec = Record(r["id"], r.get("path") or "", r["creator"], r.get("text") or "")
        rec.lon, rec.lat = r.get("lon"), r.get("lat")
        st[r["id"]] = rec
    else:
        rec = st[r["id"]]
        if r["op"] == "locate":
            rec.lon, rec.lat = float(r["lon"]), float(r["lat"])
            rec.path = r.get("path") or rec.path
        elif r["op"] in ("reopen", "edit") and r.get("text"):
            rec.text = r["text"]
        elif r["op"] == "retract":
            rec.retracted = True
    rec.events.append(ev)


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
            _apply(st, r, n)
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
    def __init__(self, root: Path):
        self.path = Path(root) / PATH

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
    def _add(st, kind, path, creator, iteration, text, at, meta) -> dict:
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        rec = {"op": "add", "id": f"M{len(st) + 1:04d}", "kind": kind, "path": path}
        rec |= {"creator": creator, "iteration": int(iteration), "text": text or ""}
        lon, lat = (None, None) if at is None else place(*at)
        return rec | {"lon": lon, "lat": lat, "meta": meta or {}}

    def add(
        self,
        kind: str,
        path: str,
        creator: str,
        iteration: int,
        text: str = "",
        at: tuple[float, float] | None = None,
        meta: dict | None = None,
    ) -> str:
        """A record; for a task, `iteration` is the one that labels it and `at` its place."""
        _, written = self._mutate(
            lambda st: [self._add(st, kind, path, creator, iteration, text, at, meta)]
        )
        return written[0]["id"]

    def add_answered(
        self, tasks: list[tuple[str, tuple[float, float], dict, str]], by: str, iteration: int
    ) -> list[str]:
        """Tasks `(path, place, meta, answer)` posted, claimed and done by `by` in one write: the
        labels a run carries over from another."""

        def go(st):
            out = []
            for i, (path, at, meta, text) in enumerate(tasks):
                rec = self._add(st, TASK, path, by, iteration, "", at, meta)
                rec["id"] = tid = f"M{len(st) + 1 + i:04d}"  # st grows only after go returns
                out += [rec, {"op": "claim", "id": tid, "by": by}]
                out.append({"op": "done", "id": tid, "by": by, "text": text})
            return out

        _, written = self._mutate(go)
        return [r["id"] for r in written if r["op"] == "add"]

    def reopen(self, id: str, iteration: int, meta: dict) -> None:
        rec = {"op": "reopen", "id": id, "kind": TASK, "iteration": int(iteration)}
        self._mutate(lambda st: [rec | {"meta": meta or {}}])

    def done(self, id: str, by: str, text: str = "") -> None:
        self._mutate(lambda st: [{"op": "done", "id": id, "by": by, "text": text}])

    def claim(self, id: str, by: str) -> Record:
        """Give the open task `id` to the job `by`, which holds no other."""

        def go(st):
            rec = st.get(id)
            if rec is None or not rec.task or rec.status != "open":
                raise ValueError(f"{id} is not an open task")
            if self.held(by, st) is not None:
                raise ValueError(f"{by} already holds a task")
            return [{"op": "claim", "id": id, "by": by}]

        return self._mutate(go)[0][id]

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

    def at(self, path, st: dict[str, Record] | None = None) -> list[Record]:
        """Records at `path`, at a view enclosing it, or inside it; shallowest first."""
        q = parse(path)
        recs = self.records(st)
        return shallowest([x for x in recs if (p := parse(x.path))[: len(q)] == q[: len(p)]])

    def by_place(self, st: dict[str, Record] | None = None) -> dict[tuple[float, float], Record]:
        return {place(*x.at): x for x in self.records(st) if x.task and x.at is not None}

    def live_places(self, st: dict[str, Record] | None = None) -> set[tuple[float, float]]:
        """Places with an open or claimed task."""
        return {place(*x.at) for x in self.tasks("open", "claimed", st=st) if x.at is not None}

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

    def place_of_jobs(self, st: dict[str, Record] | None = None) -> dict[str, tuple]:
        return {j: x.at for j, x in self.claims(st).items() if x.at is not None}

    # ---- agent side
    def locate(self, id: str, by: str, lon: float, lat: float, path: str, meta: dict) -> Record:
        key = place(lon, lat)

        def go(st):
            rec = st.get(id)
            if rec is None or rec.status != "claimed" or rec.by != by:
                raise ToolError(f"{id} is not a task you hold")
            if rec.at is not None:
                raise ToolError(f"{id} already sits at lon {rec.lon}, lat {rec.lat}")
            other = self.by_place(st).get(key)
            if other is not None:
                raise ToolError(f"that place already has task {other.id}; look elsewhere")
            op = {"op": "locate", "id": id, "lon": key[0], "lat": key[1]}
            return [op | {"path": path, "meta": meta}]

        return self._mutate(go)[0][id]

    # ---- rendering
    def fields(self, rec: Record) -> list[tuple[str, str]]:
        meta = {"path": rec.path or "whole", "lon": rec.lon, "lat": rec.lat} | rec.meta
        have = [(k, fmt) for k, fmt in FIELDS if meta.get(k) is not None]
        pairs = [fmt.format(meta[k]).partition(": ") for k, fmt in have]
        return [(label, value) for label, _, value in pairs]

    def line(self, rec: Record) -> str:
        if not rec.task:
            return f"{rec.path or 'whole'} · {rec.creator} · iteration {rec.iteration} · {rec.text}"
        bits = [rec.id, rec.kind] + [f"{k}: {v}" for k, v in self.fields(rec)]
        reopened = len(rec.history) - 1
        if reopened:
            bits.append(f"reopened: {reopened}")
        return " · ".join(bits)

    def render(self, rec: Record) -> str:
        head = f"# {rec.id} · {rec.kind} · path {rec.path or 'whole'} · by {rec.creator}"
        if rec.task:
            head += f" · {rec.status}" + (f" by {rec.by}" if rec.by else "")
        lines = [head, self.line(rec) if rec.task else rec.text]
        for k, h in enumerate(rec.history[:-1]):
            lines.append(f"earlier opening {k + 1}: {h['kind']}, iteration {h['iteration']}")
        for e in rec.events:
            if e["op"] in OPENINGS:
                continue
            when = time.strftime("%H:%M", time.localtime(e["t"]))
            what = e.get("reason") or e.get("text") or ""
            lines.append(f"[{e.get('by')} {e['op']} {when}] {what}")
        return "\n".join(lines)


def where(rec: Record, ds, earlier: Callable[[float, float], list[str]]) -> str:
    """The task's site and view as the labeler reads them, with the site's earlier labels."""
    view = f'path "{rec.path}"' if rec.path else 'path "" (the whole region)'
    if rec.at is None:
        return f"No site yet. Your view: {view}; `read` it, then `pin` a spot with x and y."
    out = f"Your site: lon {rec.lon:.5f}, lat {rec.lat:.5f}. Your view: {view}."
    before = earlier(*rec.at)
    if before:
        out += "\nEarlier labels at your site, oldest first; decide from the imagery:\n"
        out += "\n".join(before)
    return out


def briefing(
    mem: Memory,
    job: str,
    ds,
    earlier: Callable[[float, float], list[str]],
    st: dict[str, Record] | None = None,
) -> list[str]:
    """What a labeler's prompt carries and the digest refreshes: the brief and the job's task."""
    st = mem.state() if st is None else st
    brief = mem.brief(st)
    out = ["# Brief", (brief.text.strip() if brief else "No brief: work from the imagery.")]
    rec = mem.held(job, st)
    if rec is None:
        return out + ["# Your task", "none: you hold no task"]
    return out + ["# Your task", mem.line(rec), where(rec, ds, earlier)]


def tools(
    mem: Memory,
    job: str,
    bind: Callable[[float, float], None],
    *,
    ds,
    unit_m: float,
    classes: list[str],
    labels: Callable[[], tuple],
    earlier: Callable[[float, float], list[str]],
    iteration: int,
    locate: Callable[[Record, float | None, float | None], Record],
) -> dict[str, Callable]:
    """The memory tools of one job. `locate(record, x, y)` pins a held region task at a spot of
    the latest view the job read (`dira.spatial.Explorer.locate`); `earlier(lon, lat)` gives the
    place's earlier labels, one line each. `unit_m` is the labeled square's side."""
    n = depth(ds, unit_m)

    def digest(st: dict[str, Record]) -> str:
        """The plain `read_memory()` reply: the prompt's briefing refreshed, plus the label
        census and the newest notes."""
        out = briefing(mem, job, ds, earlier, st)
        places, codes = labels()
        out.append(f"# Labels by zoom-{CENSUS_ZOOM} view (paths of {CENSUS_ZOOM} digits)")
        out += census(ds, places, codes, classes)
        notes = mem.notes(st)
        newest = sorted(notes, key=lambda x: x.id)[-DIGEST_NOTES:]
        older = len(notes) - len(newest)
        tail = f", {older} older: `read_memory(path=...)` scopes them" if older else ""
        out.append(f"# Notes ({len(newest)}{tail}), shallowest first")
        out += [mem.line(x) for x in shallowest(newest)] or ["none yet: you are the first to write"]
        return "\n".join(out)

    def read_memory(
        path: str | None = None,
        kind: str | None = None,
        creator: str | None = None,
        id: str | None = None,
    ) -> str:
        st = mem.state()
        if id is not None:
            if id not in st or st[id].retracted:
                raise ToolError(f"no record {id}")
            return mem.render(st[id])
        if path is None and kind is None and creator is None:
            return digest(st)
        if kind is not None and kind not in KINDS:
            raise ToolError(f"kind must be one of {', '.join(KINDS)}")
        if path is not None:
            q = join(path_of(path, n))
            recs, where = mem.at(q, st), f'at "{q or "whole"}", above and inside'
        else:
            recs, where = shallowest(mem.records(st)), "everywhere"
        recs = [x for x in recs if kind in (None, x.kind) and creator in (None, x.creator)]
        out = [f"# {len(recs)} records {where}, shallowest first"]
        shown = recs[:DIGEST_LINES]
        out += [mem.line(x) if x.task else f"{x.id} · {x.kind} · {mem.line(x)}" for x in shown]
        if len(recs) > len(shown):
            out.append(f"+{len(recs) - len(shown)} more: a longer path or a kind narrows it")
        return "\n".join(out) if len(out) > 1 else out[0] + "\nnone here"

    read_memory.__doc__ = (
        "The shared spatial memory, for when your prompt is not enough. Plain: the prompt's "
        "brief and your task refreshed, plus the labels each zoom-2 view holds and the newest "
        "notes. `path`: every record at that view, above it and inside it (notes, tasks). "
        f"`kind` ({', '.join(KINDS)}) and `creator` (system, a sampler or a job id) filter. "
        "`id`: one record in full with its history."
    )

    def pin(x: float, y: float) -> str:
        """Pin your region task's site at `x` and `y`, percent from the left and top of the latest
        view you read (the task's view before any); the pin must fall inside the region. The
        reply gives the site's lon and lat: label the site there."""
        rec = mem.held(job)
        if rec is None:
            raise ToolError("you hold no task")
        rec = locate(rec, x, y)
        if rec.at is not None:
            bind(*rec.at)
        return f"pinned {rec.id}\n" + mem.render(rec) + "\n" + where(rec, ds, earlier)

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

    return {"read_memory": read_memory, "pin": pin, "write_memory": write_memory}
