# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fake `copilot`, `claude` and `codex` binaries for tests: one body, three wire formats.

Each fake parses its CLI's real flags, records argv in the job's run dir, and plays two roles.
A labeler connects to the HTTP tool server the flags name (Copilot `@mcp.json`, Claude
`--mcp-config`, Codex `-c mcp_servers.unit.*`), reads the memory, claims an open task, reads the
table and one image, and classifies the chip by the color inside the red outline. With FAKE_NOTE
it leaves a note; with FAKE_REGION it claims a region task, reads views of the region and pins
a site at x and y of the last one. Any other prompt is a sampler's `ctx.ask` job: it answers
FAKE_ASK (JSON; Claude first `Read`s an attached image). Answers travel the way each CLI
delivers them: a fenced JSON block in the last message (Copilot), `structured_output` in the
`result` event (Claude), the `-o` file (Codex).

FAKE_MODE: ok | malformed | error | sleep | mcpfail | blind | noview | noschema. FAKE_429_FILE
holds a countdown of start-time rate-limit failures. The MCP side is plain JSON-RPC over HTTP,
not the `mcp` client library (0.65 s of import per call)."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path

CLIS = ("copilot", "claude", "codex")
VERSIONS = {
    "copilot": "GitHub Copilot CLI 0.0.1-2 (fake).",
    "claude": "0.0.2 (Claude Code)",
    "codex": "codex-cli 0.0.3",
}

SCRIPT = r"""#!{python}
import base64, hashlib, io, json, os, random, re, sys, tomllib, urllib.request
from pathlib import Path

FLAVOR = Path(sys.argv[0]).name
VERSIONS = {versions}
argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print(VERSIONS[FLAVOR]); sys.exit(0)

def opt(flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default

DEFAULT_CLASSES = ["water", "forest", "field", "built"]

mode = os.environ.get("FAKE_MODE", "ok")
schema = None; out_file = None; image = None; mcp_spec = None; wanted = None
if FLAVOR == "copilot":
    prompt = opt("-p")
    run_dir = Path(opt("--log-dir"))
    mcp_file = next((a[1:] for a in argv if a.startswith("@")), None)
    if mcp_file:
        mcp_spec = json.loads(Path(mcp_file).read_text())["mcpServers"]["unit"]
    i = argv.index("--available-tools")
    avail = []
    for a in argv[i + 1:]:
        if a.startswith("--"):
            break
        avail.append(a)
    wanted = {a.split("-", 1)[1] for a in avail if a.startswith("unit-")}
    image = opt("--attachment")
elif FLAVOR == "claude":
    prompt = opt("-p")
    mcp_file = opt("--mcp-config")
    run_dir = Path(mcp_file).parent if mcp_file else Path(opt("--add-dir"))
    if mcp_file:
        mcp_spec = json.loads(Path(mcp_file).read_text())["mcpServers"]["unit"]
    if "--json-schema" in argv:
        schema = json.loads(opt("--json-schema"))
    m = re.search(r"^Read (\S+) first", prompt)
    image = m.group(1) if m else None
else:
    prompt = argv[1]  # `codex exec <prompt> ...`
    out_file = Path(opt("-o"))
    run_dir = out_file.parent
    conf = tomllib.loads("\n".join(
        a.split("=", 1)[0] + " = " + a.split("=", 1)[1]
        for i, a in enumerate(argv) if i > 0 and argv[i - 1] == "-c"))
    mcp_spec = (conf.get("mcp_servers") or {}).get("unit")
    if mcp_spec is not None:
        wanted = set(mcp_spec.get("enabled_tools") or [])
    if "--output-schema" in argv:
        schema = json.loads(Path(opt("--output-schema")).read_text())
    image = opt("-i")

(run_dir / "argv.json").write_text(json.dumps(argv))
counter = Path(os.environ.get("FAKE_COUNTER", "/dev/null"))
if str(counter) != "/dev/null":
    with counter.open("a") as f:
        f.write("call\n")
def bind(name):
    # the per-job state: the rng seeded by the job's run dir, the role and the classes read off
    # the prompt
    global rng, ROLE, CLASSES
    digest = hashlib.md5(name.encode()).hexdigest()[:8]
    rng = random.Random(int(os.environ.get("FAKE_SEED", "0")) * 100003 + int(digest, 16))
    ROLE = "labeler" if "label one location" in prompt else "asker"
    m = re.search(r"Classes: (.+?), or unknown", prompt)
    CLASSES = [c.strip() for c in m.group(1).split(",")] if m else DEFAULT_CLASSES

bind(run_dir.name)
USAGE_CLAUDE = {"input_tokens": 1000, "output_tokens": 500,
                "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 4000}
USAGE_CODEX = {"input_tokens": 3000, "cached_input_tokens": 2000, "cache_write_input_tokens": 4000,
               "output_tokens": 500, "reasoning_output_tokens": 300}

def emit(d):
    sys.stdout.write(json.dumps(d) + "\n"); sys.stdout.flush()

def usage_copilot(out_tokens):
    Path(opt("--usage-output-file")).write_text(json.dumps({"totalPremiumRequestCost": 1,
        "tokenDetails": {"input": {"tokenCount": 1000}, "output": {"tokenCount": out_tokens},
        "cache_read": {"tokenCount": 2000}, "cache_write": {"tokenCount": 4000}},
        "modelMetrics": {"gpt-6-astra": {"usage": {"reasoningTokens": 300}}}}))

def start():
    if FLAVOR == "codex":
        emit({"type": "thread.started", "thread_id": "fake"}); emit({"type": "turn.started"})
    elif FLAVOR == "copilot":
        emit({"type": "user.message", "data": {"content": prompt[:80]}})

def servers(status):
    if FLAVOR == "copilot":
        if status == "connected":
            loaded = {"servers": [{"name": "unit", "status": status}]}
            emit({"type": "session.mcp_servers_loaded", "data": loaded})
        else:
            why = "failed to initialize MCP client: JSON-RPC error: -32022: handshake not accepted"
            st = {"serverName": "unit", "status": "failed", "error": why}
            emit({"type": "session.mcp_server_status_changed", "data": st})
    elif FLAVOR == "claude":
        listed = [{"name": "unit", "status": status}] if mcp_spec is not None else []
        emit({"type": "system", "subtype": "init", "mcp_servers": listed, "mcp_server_errors": [],
              "tools": ["Read"] if image else [], "model": opt("--model", "fake")})

def tool_event(tool, args):
    if FLAVOR == "copilot":
        d = {"mcpServerName": "unit", "mcpToolName": tool, "arguments": args}
        d["toolName"] = f"unit-{tool}"
        emit({"type": "tool.execution_start", "data": d})
    elif FLAVOR == "claude":
        block = {"type": "tool_use", "name": f"mcp__unit__{tool}", "input": args}
        emit({"type": "assistant", "message": {"content": [block]}})
    else:
        item = {"type": "mcp_tool_call", "server": "unit", "tool": tool, "arguments": args}
        item["status"] = "completed"
        emit({"type": "item.completed", "item": item})

def finish(obj, text="Decision:\n```json\n{}\n```"):
    body = text.format(json.dumps(obj))
    if FLAVOR == "copilot":
        emit({"type": "assistant.message", "data": {"content": body}})
        usage_copilot(500); emit({"type": "result", "exitCode": 0})
    elif FLAVOR == "claude":
        res = {"type": "result", "subtype": "success", "is_error": False, "result": body,
               "total_cost_usd": 0.0123, "usage": USAGE_CLAUDE, "num_turns": 3}
        res["session_id"] = "fake"
        if mode != "noschema":
            res["structured_output"] = obj
        emit(res)
    else:
        emit({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(obj)}})
        emit({"type": "turn.completed", "usage": USAGE_CODEX})
        out_file.write_text(json.dumps(obj))
    sys.exit(0)

def fail_rate_limit():
    if FLAVOR == "copilot":
        emit({"type": "session.error", "data": {"message": "rate limit"}}); usage_copilot(10)
        emit({"type": "result", "exitCode": 1})
    elif FLAVOR == "claude":
        servers("connected")
        emit({"type": "system", "subtype": "api_retry", "error": "rate_limit"})
        emit({"type": "result", "subtype": "error_during_execution", "is_error": True,
              "result": "rate limit exceeded", "usage": USAGE_CLAUDE, "total_cost_usd": 0.001})
    else:
        emit({"type": "error", "message": "429 rate limit"})
        emit({"type": "turn.failed", "error": {"message": "429 rate limit"}})
    sys.stderr.write("rate limit exceeded\n"); sys.exit(1)

def fail_mcp():
    if FLAVOR == "codex":
        sys.stderr.write("MCP client for `unit` failed to start: handshake not accepted\n")
        sys.exit(1)
    servers("failed")
    text = "I could not read the site.\n```json\n{}\n```"
    finish({"label": "unknown", "confidence": "low", "reason": "The read tool is unavailable."},
           text=text)

def image_read():  # Claude sees an attached image through Read; the other CLIs attach it
    if FLAVOR == "claude" and image and mcp_spec is None and mode != "noview":
        block = {"type": "tool_use", "name": "Read", "input": {"file_path": image}}
        emit({"type": "assistant", "message": {"content": [block]}})

HUES = [(40, 90, 200), (40, 160, 60), (200, 190, 80), (150, 150, 150)]

def classify(png: bytes) -> str:
    from PIL import Image
    import numpy as np
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    if a.shape[1] > 1.5 * a.shape[0]:  # imagery beside the map: the chip is the left half
        a = a[:, : a.shape[1] // 2]
    red = (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] < 60)
    ys, xs = np.nonzero(red)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (a.shape[0] // 2, a.shape[1] // 2)
    px = a[cy - 2:cy + 3, cx - 2:cx + 3].reshape(-1, 3)
    px = px[~((px[:, 0] > 200) & (px[:, 1] < 60) & (px[:, 2] < 60))]
    col = px.mean(0) if len(px) else a[cy, cx]
    d = [sum((c - h) ** 2 for c, h in zip(col, hue)) for hue in HUES]
    return CLASSES[d.index(min(d)) % len(CLASSES)]

def unwrap(msg):  # a JSON-RPC reply's result, or its error raised
    if "error" in msg:
        raise RuntimeError(json.dumps(msg["error"]))
    return msg["result"]

class Server:  # the run's tool server over streamable HTTP, one token per job
    def __init__(self, spec):
        self.url = spec["url"]
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "MCP-Protocol-Version": "2025-06-18"}
        # headers come as a dict: Copilot's and Claude's `headers`, Codex's `http_headers`
        for name, value in (spec.get("headers") or spec.get("http_headers") or {}).items():
            self.headers[name] = value
        self.n = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": f"fake-{FLAVOR}", "version": "0"}})

    def send(self, msg):
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode(), headers=self.headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def request(self, method, params):
        self.n += 1
        body = self.send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        return unwrap(json.loads(body))

    def list_tools(self):
        return self.request("tools/list", {})["tools"]

    def call_tool(self, name, args):  # a ToolError comes back as content with isError
        r = self.request("tools/call", {"name": name, "arguments": args})
        return r["content"], not r.get("isError", False)

def call(s, tool, args):
    tool_event(tool, args)
    content, ok = s.call_tool(tool, args)
    text = "\n".join(c["text"] for c in content if c["type"] == "text")
    return text, [c for c in content if c["type"] == "image"], ok

TASK_ID = re.compile(r"^(M\d{4,}) · ", re.M)
GRANTED = re.compile(r"^granted (M\d{4,})", re.M)
REGION_LINE = re.compile(r"^(M\d{4,}) · label · path: ", re.M)  # a task line without a unit
LONLAT = re.compile(r"lon: (-?[\d.]+) · lat: (-?[\d.]+)")

def place(text):  # the lon and lat of the newest record line in a reply
    found = LONLAT.findall(text)
    return {"lon": float(found[-1][0]), "lat": float(found[-1][1])} if found else {}

def open_ids(text):  # only task lines start with an id; the prompt carries the open tasks
    section = text.split("# Open tasks", 1)[-1]
    return TASK_ID.findall(section), REGION_LINE.findall(section)

def claim(s):
    ids, _ = open_ids(prompt)
    # The harness already shuffles the briefing per job. Session ids and tool-call ids must
    # not change either task preference or the seeded classification errors across transports.
    if not ids:
        return None, ""
    text, _, ok = call(s, "claim_task", {"tasks": ids[:5]})
    m = GRANTED.search(text) if ok else None
    return (m.group(1), text) if m else (None, "")

def region(s):
    _, ids = open_ids(prompt)
    if not ids:
        return None, "", False
    text, _, ok = call(s, "claim_task", {"tasks": [ids[0]]})
    m = GRANTED.search(text) if ok else None
    if m is None:
        return None, "", False
    if m.group(1) not in ids:  # the region task was taken: a unit task was granted instead
        return m.group(1), text, False
    call(s, "read_memory", {})
    text, _, ok = call(s, "read", {"path": ""})
    n = int(re.search(r"zoom \d+ of (\d+)", text).group(1))
    for start in ("1", "2", "4"):
        path = ""
        for _ in range(n):
            path = f"{path}/{start}" if path else start
            text, _, ok = call(s, "read", {"path": path})
            assert ok, text
        call(s, "write_memory", {"text": "fake note: bright bare patch here", "path": path})
        for x, y in ((50, 50), (25, 75), (75, 25)):
            text, _, ok = call(s, "claim_task", {"tasks": [ids[0]], "x": x, "y": y})
            if ok:
                return ids[0], text, True
    return ids[0], "", True

def read_site(s, listed, where):
    imgs, texts = [], []
    for t in listed:  # the reader: the table, then one image, at the site's lon and lat
        if t["name"] != "read":
            continue
        m = re.search(r"the ([\d.]+) m square", t.get("description") or "")
        for args in [{}] + ([{"buffer": 8 * float(m.group(1))}] if m else []):
            text, im, _ = call(s, t["name"], where | args)
            imgs += im
            texts.append(text)
    return imgs, texts

def session():
    s = Server(mcp_spec)
    listed = s.list_tools()
    tools = {t["name"] for t in listed}
    if wanted is not None:
        assert wanted <= tools, (wanted, tools)
    servers("connected")
    task, task_text, held = None, "", False
    if os.environ.get("FAKE_REGION"):
        task, task_text, held = region(s)
    if task is None and not held:
        task, task_text = claim(s)
    if task is None:
        return {}
    m = re.search(r"unit: (\d+)", task_text)  # errors depend on the site, not on the job
    if m:
        rng.seed(int(os.environ.get("FAKE_SEED", "0")) * 100003 + int(m.group(1)))
    where = place(task_text)
    imgs, texts = read_site(s, listed, where)
    post = os.environ.get("FAKE_NOTE")
    if post and (wanted is None or "write_memory" in wanted):
        note = f"- fake note from {run_dir.name}"
        call(s, "write_memory", {"text": note, "path": "1/2"})
    png = base64.b64decode(imgs[0]["data"]) if imgs else None
    earlier = "Earlier labels at your site" in task_text
    return {"texts": texts, "png": png, "n_imgs": len(imgs), "task": task, "again": earlier}

flaky = os.environ.get("FAKE_429_FILE")  # a start-time rate limit: nothing has started yet
if flaky and Path(flaky).exists() and int(Path(flaky).read_text() or "0") > 0:
    Path(flaky).write_text(str(int(Path(flaky).read_text()) - 1))
    sys.stderr.write('Error: Failed to load models\n\nError: 429 "too many requests"\n')
    sys.exit(1)

def dispatch():
    start()
    if mode == "sleep":
        import time; time.sleep(float(os.environ.get("FAKE_SLEEP", "5")))
        sys.exit(0)
    if mode == "error":
        fail_rate_limit()
    if mode == "malformed":
        servers("connected"); image_read(); finish({"label": 7})
    if mode == "mcpfail":
        fail_mcp()
    if mode == "blind":  # a valid answer without ever touching the unit server
        servers("connected")
        finish({"label": CLASSES[0], "confidence": "high", "reason": "fake guessed blind"})
    role_flow()

def role_flow():
    if ROLE == "asker":  # a sampler's `ctx.ask`: the scripted answer
        servers("connected")
        image_read()
        ac = counter.with_name("ask_calls.txt") if str(counter) != "/dev/null" else None
        if ac:
            with ac.open("a") as f:
                f.write("ask\n")
        finish(json.loads(os.environ.get("FAKE_ASK", "{}")))

    got = session()
    task, png = got.get("task"), got.get("png")
    seen = classify(png) if png is not None else "unknown"
    err = float(os.environ.get("FAKE_ERROR", "0.1"))
    abstain = float(os.environ.get("FAKE_ABSTAIN", "0.05"))
    if task is None:
        finish({"label": "unknown", "confidence": "low", "reason": "no open task"})
    elif not got.get("again") and rng.random() < abstain:
        finish({"label": "unknown", "confidence": "low", "reason": "fake abstain"})
    elif not got.get("again") and rng.random() < err:
        wrong = rng.choice([c for c in CLASSES if c != seen])
        finish({"label": wrong, "confidence": "medium", "reason": "fake error"})
    else:
        tag = "again: " if got.get("again") else ""
        reason = f"{tag}fake saw {seen} in {got['n_imgs']} images; {got['texts'][0][:40]}"
        finish({"label": seen, "confidence": "high", "reason": reason})

dispatch()
"""


def _executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def install(
    tmp_path: Path, setenv: Callable[[str, str], None], cli: str = "copilot", **env: str
) -> Path:
    """Install the fake `cli` first on PATH via setenv (monkeypatch.setenv or os.environ)."""
    if cli not in CLIS:
        raise ValueError(f"unknown cli {cli!r}")
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / cli
    script = SCRIPT.replace("{python}", sys.executable).replace("{versions}", repr(VERSIONS))
    _executable(exe, script)
    setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    setenv("FAKE_COUNTER", str(tmp_path / "calls.txt"))
    for k, v in env.items():
        setenv(k, v)
    return exe


def calls(tmp_path: Path, role: str = "") -> int:
    """Fake CLI starts so far; `role="ask"` counts the samplers' `ctx.ask` jobs alone."""
    p = tmp_path / ("ask_calls.txt" if role == "ask" else "calls.txt")
    return len(p.read_text().splitlines()) if p.exists() else 0
