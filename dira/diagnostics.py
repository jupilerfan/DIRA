# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""diagnostics.html, written next to report.md: the shared memory replayed iteration by
iteration on a pannable satellite map (notes as stickers), every agent job's reasoning, tool
calls, chips and answer (cc.jsonl in the three CLIs' dialects, tools.jsonl, result.json), and
where the run's wall clock went (timing.jsonl for the head stages, the jobs' segments)."""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image

from dira import quadtree, render
from dira.agents import runners
from dira.agents.runner import _FENCE, read_jsonl
from dira.agents.runners.copilot import INFO_CHUNKS, is_acp, updates
from dira.core import read_json
from dira.memory import OPENINGS, TASK_KINDS, Memory, Record
from dira.project import LABELER_TOOLS, Project

PAGE = Path(__file__).with_name("diagnostics.html")
CHIP_PX = 256
TEXT_MAX = 4000
PARSERS = {"copilot": "_copilot", "claude": "_claude", "codex": "_codex"}
JOB_ITERS = 10  # the page holds the agent jobs of this many latest iterations: a long run's
# pages would otherwise grow with every iteration, each one written after every iteration


def corners(ds) -> list[list[float]] | None:
    """WGS84 [lon, lat] of the grid's corners (top-left, top-right, bottom-left,
    bottom-right), or None when the data has no geography."""
    from rasterio.warp import transform as warp

    T = ds.unit_transform
    if T is None or ds.crs is None:
        return None
    n = int(ds.side)
    xs, ys = zip(*(T * p for p in ((0, 0), (n, 0), (0, n), (n, n))), strict=True)
    lon, lat = warp(ds.crs, "EPSG:4326", list(xs), list(ys))
    return [[float(x), float(y)] for x, y in zip(lon, lat, strict=True)]


def run_dirs(project: Project) -> dict[str, tuple[int, str, Path]]:
    """Every job by the name the memory knows it under: a labeler by its run dir's name, the
    judge of iteration t as `judge{t}`."""
    out: dict[str, tuple[int, str, Path]] = {}
    for t, d in project.iterations():
        if (d / "runs" / "judge").is_dir():
            out[f"judge{t}"] = (t, "judge", d / "runs" / "judge")
        for rd in sorted((d / "runs" / "label").glob("*")):
            if rd.is_dir():
                out[rd.name] = (t, "label", rd)
    return out


JUDGES = ("judge", "JudgeSampler")  # the judge's records, and its sampler in runs before Oct 2026


def events(rec: Record, side: int, runs: dict, judges=JUDGES) -> list[dict]:
    """The record's events as the page replays them. A task the judge posts is for the iteration
    after the judge run; its findings share the judge's iteration."""
    out: list[dict] = []
    it, kind = 0, None
    for e in rec.events:
        if e["op"] in OPENINGS:
            it, kind = int(e["iteration"]), e["kind"]
        meta = e.get("meta") or {}
        by = e.get("by") or meta.get("found_by") or (rec.creator if e["op"] == "add" else None)
        judged = by in judges  # a finding, or a task a judging sampler posted
        job = f"judge{it - (1 if kind in TASK_KINDS else 0)}" if judged else by
        ev = {"n": e["n"], "t": e["t"], "op": e["op"], "id": rec.id, "it": it, "by": by}
        ev |= {"job": job if job in runs else None, "kind": kind}
        ev["stage"] = runs[job][1] if job in runs else None  # "label" or "judge"
        ev |= {k: e[k] for k in ("reason", "decision", "next", "similar") if e.get(k)}
        if e["op"] == "done" and e.get("text"):
            ev["text"] = e["text"]
        if "path" in e:
            ev["path"] = e["path"]
        if e["op"] in ("locate", "reopen") and meta:
            ev["meta"] = meta
        if e.get("unit") is not None:
            fx, fy = quadtree.unit_frac(side, e["unit"])
            ev["fx"], ev["fy"] = round(fx, 5), round(fy, 5)
        out.append(ev)
    return out


def record(mem: Memory, rec: Record) -> dict:
    return {
        "id": rec.id,
        "kind": rec.kind,
        "path": rec.path,
        "creator": rec.creator,
        "text": rec.text,
        "score": rec.meta.get("score"),  # the judge's verdict carries its score
        "fields": [f for f in mem.fields(rec) if f[0] != "task"],
    }


def job(run_dir: Path, t: int, stage: str) -> tuple[list[dict], dict | None]:
    """A job's segments and its summary; a finished run dir never changes, so the parse is
    cached for the process (the loop exports after every iteration)."""
    try:
        mtime = (run_dir / "result.json").stat().st_mtime
    except OSError:
        mtime = None
    return _job(run_dir, t, stage, mtime)


def prompt_span(evs: list[dict]) -> tuple[float, float] | None:
    """The prompt's measured start and end: the ACP result line's stamps, or the first and
    last model call of a Copilot `-p` stream; None for a stream without either."""
    for e in reversed(evs):
        if "acp" in e and e.get("t0") is not None and e.get("t1") is not None:
            return float(e["t0"]), float(e["t1"])
    starts, ends = [], []
    for e in evs:
        target = {"model.call_start": starts, "model.call_finished": ends}.get(e.get("type"))
        if target is not None and isinstance(e.get("timestamp"), str):
            try:
                target.append(datetime.fromisoformat(e["timestamp"]).timestamp())
            except ValueError:
                continue
    return (min(starts), max(ends)) if starts and ends else None


@lru_cache(maxsize=1024)
def _job(run_dir: Path, t: int, stage: str, _mtime: float | None) -> tuple[list[dict], dict | None]:
    """Segments: the tool calls, and the gaps around them cut at the prompt's measured
    boundaries into boot, model time and exit. A stream without boundaries (Claude, Codex, a
    retried job, whose cc.jsonl holds one try) keeps the estimate: boot until the first call,
    model between calls, exit after the last; a job without a tool log is one span."""
    res = read_json(run_dir / "result.json", {})
    t_start, t_end = float(res.get("t_start") or 0), float(res.get("t_end") or 0)
    if not t_start:
        return [], None
    lane = f"{t}/{run_dir.name}"
    base = {"lane": lane, "iteration": t, "stage": stage}
    out: list[dict] = []
    cursor = t_start
    calls = sorted(read_jsonl(run_dir / "tools.jsonl"), key=lambda c: c.get("t", 0))
    evs = read_jsonl(run_dir / "cc.jsonl")
    prompt = prompt_span(evs) if res.get("attempts", 1) == 1 else None
    if prompt is not None and not (t_start <= prompt[0] <= prompt[1] <= t_end):
        prompt = None
    parts: list[tuple[str | None, float, float]] = [(None, t_start, t_end)]  # one guess
    if prompt is not None:
        parts = [("boot", t_start, prompt[0]), ("model", *prompt), ("exit", prompt[1], t_end)]

    def gap(end: float, cat: str, name: str) -> None:
        """The stretch from the cursor to `end`, as the parts of the job it falls in; `cat`
        and `name` are the guess for a job without measured boundaries."""
        for part, start, stop in parts:
            lo, hi = max(cursor, start), min(end, stop)
            if hi > lo:
                out.append(base | {"cat": part or cat, "name": part or name, "t0": lo, "t1": hi})

    for c in calls:
        t0 = float(c["t"])
        t1 = t0 + int(c.get("dur_ms") or 0) / 1000
        cat, name = ("boot", "boot") if not out else ("model", f"model → {c['tool']}")
        gap(t0, cat, name)
        out.append(base | {"cat": "tool", "name": str(c["tool"]), "t0": t0, "t1": t1})
        cursor = max(cursor, t1)
    if calls or prompt is not None:
        gap(t_end, "exit", "exit")
    ok = "ok" if res.get("ok") else f"failed: {str(res.get('note', ''))[:80]}"
    detail = f"{ok} · {res.get('attempts', 1)} attempt(s) · ${res.get('cost_usd') or 0:.2f}"
    out.append(base | {"cat": "job", "name": lane, "t0": t_start, "t1": t_end, "detail": detail})
    summary = {
        "stage": stage,
        "iteration": t,
        "ok": bool(res.get("ok")),
        "note": str(res.get("note") or ""),
        "usd": res.get("cost_usd"),
        "wall_s": res.get("wall_s"),
        "model": res.get("model") or "",
        "calls": len(calls),
        "run_dir": str(run_dir),
        "answer": res.get("data"),
        "steps": steps(run_dir, calls, res.get("runner"), evs),
    }
    return out, summary


def _texts(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text") or "" for c in content or [] if c.get("type") == "text")


def _chip(b64: str) -> str | None:
    """A chip the agent saw, shrunk to CHIP_PX and re-encoded so the page stays small."""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception:  # noqa: BLE001 - a corrupt chip is not worth failing the page
        return None
    img.thumbnail((CHIP_PX, CHIP_PX))
    return data_url(img)


def images(run_dir: Path) -> list[tuple[str, str]]:
    """Every image the job's tools returned, as the agent saw it: (mime type, base64), in the
    order of the `n` its steps' shrunk `imgs` carry."""
    runner = read_json(run_dir / "result.json", {}).get("runner")
    return [i["raw"] for s in steps(run_dir, [], runner, full=True) for i in s.get("imgs", [])]


def _tool(name: str, args) -> dict:
    return {"k": "tool", "name": name, "args": args or {}, "ok": None, "ms": None, "t": None}


def _result(step: dict, content, images: list | None = None) -> None:
    """Fill a tool step from an MCP result: text, and the images as returned (steps() shrinks
    them)."""
    step["text"] = _texts(content)[:TEXT_MAX]
    cap = step["text"].split("\n")[0][:160]
    imgs = []
    for c in content if isinstance(content, list) else images or []:
        if c.get("type") != "image":
            continue
        src = c.get("source") or {}
        if data := c.get("data") or src.get("data"):
            mime = c.get("mimeType") or src.get("media_type") or "image/png"
            imgs.append({"raw": (mime, data), "cap": cap})
    if imgs:
        step["imgs"] = imgs


def _before_says(steps: list[dict], step: dict) -> None:
    """File a step ahead of the trailing messages it logically preceded."""
    i = len(steps)
    while i and steps[i - 1]["k"] == "say":
        i -= 1
    steps.insert(i, step)


def _acp(evs: list[dict], steps: list[dict], prefix: str) -> None:
    """Copilot over ACP: message and thought chunks merged into one step each, tool calls
    paired to their updates by id."""
    tools: dict[str, dict] = {}
    for u in updates(evs):
        kind = u.get("sessionUpdate")
        if kind in ("agent_message_chunk", "agent_thought_chunk"):
            text = str((u.get("content") or {}).get("text") or "")
            if kind == "agent_message_chunk" and text.startswith(INFO_CHUNKS):
                continue
            k = "say" if kind == "agent_message_chunk" else "think"
            if steps and steps[-1]["k"] == k:
                steps[-1]["text"] += text
            else:
                steps.append({"k": k, "text": text, "opaque": False})
        elif kind == "tool_call":
            title = str(u.get("title") or "?")
            name = title.removeprefix(prefix)
            if name not in LABELER_TOOLS:  # a label rather than the name: the tool it names
                slug = title.lower().replace(" ", "_")
                name = next((t for t in LABELER_TOOLS if t in slug), name)
            step = _tool(name, u.get("rawInput"))
            tools[str(u.get("toolCallId"))] = step
            steps.append(step)
        elif kind == "tool_call_update":
            step = tools.get(str(u.get("toolCallId")))
            if step is None:
                continue
            status = u.get("status")
            if status in ("completed", "failed"):
                step["ok"] = status == "completed"
            if u.get("rawInput") and not step.get("args"):
                step["args"] = u["rawInput"]
            content = [
                c.get("content") or {}
                for c in (u.get("content") or [])
                if isinstance(c, dict) and c.get("type") == "content"
            ]
            raw = u.get("rawOutput")
            if isinstance(raw, dict) and raw.get("contents"):
                content = raw["contents"]
            if content:
                _result(step, content)
    for s in steps:
        if s["k"] == "think" and not s["text"].strip():
            s["opaque"] = True


def _copilot(evs: list[dict], steps: list[dict], prefix: str) -> None:
    if is_acp(evs):
        return _acp(evs, steps, prefix)
    tools: dict[str, dict] = {}
    for e in evs:
        t, d = e.get("type"), e.get("data") or {}
        if t == "assistant.reasoning":  # arrives after the message it preceded
            text = d.get("content") or ""
            _before_says(steps, {"k": "think", "text": text, "opaque": not text})
        elif t == "assistant.message" and str(d.get("content") or "").strip():
            steps.append({"k": "say", "text": d["content"]})
        elif t == "tool.execution_start":
            name = str(d.get("mcpToolName") or d.get("toolName") or "?")
            step = _tool(name.removeprefix(prefix), d.get("arguments"))
            tools[str(d.get("toolCallId"))] = step
            steps.append(step)
        elif t == "tool.execution_complete":
            step = tools.get(str(d.get("toolCallId")))
            if step is None:
                continue
            step["ok"] = bool(d.get("success", True))
            r = d.get("result")
            if isinstance(r, dict):
                content = r.get("contents") or r.get("content") or ""
                _result(step, content, r.get("binaryResultsForLlm"))
            elif isinstance(r, str):
                step["text"] = r[:TEXT_MAX]
            if err := d.get("error"):
                step["error"] = err.get("message") if isinstance(err, dict) else str(err)


def _claude(evs: list[dict], steps: list[dict], prefix: str) -> None:
    tools: dict[str, dict] = {}
    for e in evs:
        msg = e.get("message") or {}
        content = msg.get("content") if isinstance(msg, dict) else None
        if e.get("type") == "assistant" and isinstance(content, list):
            for b in content:
                kind = b.get("type")
                if kind == "thinking":
                    text = b.get("thinking") or ""
                    steps.append({"k": "think", "text": text, "opaque": not text})
                elif kind == "text" and str(b.get("text") or "").strip():
                    steps.append({"k": "say", "text": b["text"]})
                elif kind == "tool_use" and b.get("name") != "StructuredOutput":  # the answer
                    step = _tool(str(b.get("name") or "?").removeprefix(prefix), b.get("input"))
                    tools[str(b.get("id"))] = step
                    steps.append(step)
        elif e.get("type") == "user" and isinstance(content, list):
            for b in content:
                if b.get("type") != "tool_result":
                    continue
                step = tools.get(str(b.get("tool_use_id")))
                if step is None:
                    continue
                step["ok"] = not b.get("is_error", False)
                _result(step, b.get("content") or "")


def _codex(evs: list[dict], steps: list[dict], prefix: str) -> None:
    tools: dict[str, dict] = {}
    for e in evs:
        item = e.get("item") or {}
        t, kind = e.get("type"), item.get("type")
        text = str(item.get("text") or "")
        if t == "item.completed" and kind == "agent_message" and text.strip():
            steps.append({"k": "say", "text": text})
        elif t == "item.completed" and kind == "reasoning":
            steps.append({"k": "think", "text": text, "opaque": not text})
        elif kind == "mcp_tool_call":
            step = tools.get(str(item.get("id")))
            if step is None:
                step = _tool(str(item.get("tool") or "?"), item.get("arguments"))
                tools[str(item.get("id"))] = step
                steps.append(step)
            if t == "item.completed":
                step["ok"] = item.get("error") is None and item.get("status") != "failed"
                r = item.get("result") or {}
                _result(step, r.get("content") or "" if isinstance(r, dict) else r)
                if err := item.get("error"):
                    step["error"] = str(err.get("message") if isinstance(err, dict) else err)


def steps(
    run_dir: Path,
    calls: list[dict],
    runner: str | None,
    events: list[dict] | None = None,
    full: bool = False,
) -> list[dict]:
    """The job's steps in order: reasoning, messages and tool calls from cc.jsonl in the
    runner's dialect, then the unit server's log (tools.jsonl) paired to the calls by order
    within each tool name, so every call carries the server's clock and duration. A run dir
    without a stream, or from an unknown runner, still lists the logged calls. The last message
    is the answer, shown without the JSON the runner already parsed into result.json. `events`
    is cc.jsonl already read, when the caller has it. Each image is numbered `n` in the job
    and shrunk to a data URL; `full` keeps it as the agent saw it, in `raw`."""
    out: list[dict] = []
    if runner in PARSERS:
        prefix = runners.get(runner).namespaced("")
        evs = read_jsonl(run_dir / "cc.jsonl") if events is None else events
        globals()[PARSERS[runner]](evs, out, prefix)
    queues: dict[str, list[dict]] = {}
    for c in calls:
        queues.setdefault(str(c.get("tool")), []).append(c)
    for failed in (False, True):  # a call the CLI rejected never reached the server's log
        for s in out:
            if s["k"] == "tool" and (s["ok"] is False) == failed and queues.get(s["name"]):
                _apply_row(s, queues[s["name"]].pop(0))
    for c in sorted((r for q in queues.values() for r in q), key=lambda r: r.get("t") or 0):
        s = _tool(str(c.get("tool")), None)
        _apply_row(s, c)
        _before_says(out, s)
    for n, i in enumerate(i for s in out for i in s.get("imgs", [])):
        i["n"] = n
    for s in [] if full else out:
        if "imgs" in s:  # a corrupt image keeps its number, so `n` still finds the rest
            imgs = [
                {"src": u, "cap": i["cap"], "n": i["n"]}
                for i in s["imgs"]
                if (u := _chip(i["raw"][1]))
            ]
            s.pop("imgs")
            if imgs:
                s["imgs"] = imgs
    tail = [s for s in out if s["k"] != "think"]
    if tail and tail[-1]["k"] == "say":  # a message after the last call is the answer
        last = tail[-1]
        text = _FENCE.sub("", last["text"]).strip()
        if text.startswith("{") and text.endswith("}"):
            text = ""
        last.update(k="answer", text=text)
    return out


SLACK = 0.002  # s: logs from before Sep 2026 truncated the duration to whole milliseconds


def step_of(steps: list[dict], t: float) -> int | None:
    """The index of the tool call that was running at time `t` (the memory stamps its events
    with the unit server's clock, the same one the tool log uses)."""
    for i, s in enumerate(steps):
        if s["k"] == "tool" and s.get("t") is not None:
            if s["t"] <= t <= s["t"] + (s.get("ms") or 0) / 1000 + SLACK:
                return i
    return None


def _apply_row(s: dict, r: dict) -> None:
    s["t"] = r.get("t")
    if s.get("ms") is None:
        s["ms"] = r.get("dur_ms")
    if s.get("ok") is None:
        s["ok"] = r.get("ok")
    if not s.get("args") and r.get("args"):
        s["args"] = {k: v for k, v in r["args"].items() if v is not None}


def collect_timing(project: Project, runs: dict) -> tuple[dict, dict]:
    """Head spans and every job's segments (epoch seconds), plus a summary per job key."""
    spans: list[dict] = [
        {"lane": "head", "cat": r["name"], "name": r["name"], "iteration": r.get("iteration")}
        | {"t0": float(r["t0"]), "t1": float(r["t1"])}
        for r in read_jsonl(project.root / "timing.jsonl")
    ]
    summaries = {}
    for key, (t, stage, rd) in runs.items():
        js, summary = job(rd, t, stage)
        spans += js
        if summary:
            summaries[key] = summary
    heads = [s for s in spans if s["lane"] == "head"] or spans
    ts = [s["t0"] for s in heads] + [s["t1"] for s in heads]
    profile = {
        "t0": min(ts) if ts else 0.0,
        "t1": max(ts) if ts else 0.0,
        "spans": sorted(spans, key=lambda s: (s["t0"], s["t1"])),
    }
    return profile, summaries


def data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def collect(project: Project, t: int) -> dict:
    pipeline = project.pipeline
    side = int(pipeline.dataset.side)
    runs = run_dirs(project)
    mem = Memory(project.root)  # the page shows everything the log holds, ablation or not
    recs = mem.records()
    from dira.samplers import judging

    judges = set(JUDGES) | set(judging(pipeline.samplers))
    flat = sorted((e for r in recs for e in events(r, side, runs, judges)), key=lambda e: e["n"])
    first = max(0, t - JOB_ITERS + 1)
    recent = {k: v for k, v in runs.items() if v[0] >= first}
    profile, jobs = collect_timing(project, recent)
    for e in flat:  # the tool call that wrote the event, for the page to highlight
        if e["job"] in jobs:
            e["step"] = step_of(jobs[e["job"]]["steps"], e["t"])
    return {
        "name": project.meta["name"],
        "image": project.meta["image"],
        "root": str(project.root),
        "iteration": t,
        "jobs_from": first,
        "depth": quadtree.depth(side),
        "corners": corners(pipeline.dataset),
        "classes": list(pipeline.classes),
        "colors": render.colors_for(list(pipeline.classes), pipeline.colors),
        "constants": project.k,
        "task_kinds": list(TASK_KINDS),
        "records": [record(mem, r) for r in recs],
        "events": flat,
        "jobs": jobs,
        "profile": profile,
    }


def write(project: Project, t: int, out: Path) -> Path:
    data = json.dumps(collect(project, t), default=str).replace("</", "<\\/")
    out.write_text(PAGE.read_text().replace("__DATA__", data))
    return out
