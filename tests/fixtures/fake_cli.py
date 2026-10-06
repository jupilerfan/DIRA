# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fake `copilot`, `claude` and `codex` binaries for tests: one body, three wire formats.

Each fake parses its CLI's real flags, records argv in the job's run dir, and plays the two roles.
A labeler connects to the unit MCP server the flags name (Copilot `@mcp.json`, Claude
`--mcp-config`, Codex `-c mcp_servers.unit.*`), reads the memory, claims an open task, reads the
table and one image, and classifies the chip by the color inside the red outline. A labeler
granted a `review` task reviews it; with FAKE_NOTE it leaves a note; with FAKE_EXPLORE it claims
a judge explore task, reads views of the region and pins a site at x and y of the last one. The
judge returns a scripted score (Claude's first `Read`s the sheet). Answers travel the way each CLI
delivers them: a fenced JSON block in the last message (Copilot), `structured_output` in the
`result` event (Claude), the `-o` file (Codex).

FAKE_MODE: ok | malformed | error | sleep | mcpfail | blind | noview | noschema. FAKE_429_FILE
holds a countdown of start-time rate-limit failures. The MCP side is newline-delimited JSON-RPC
over the server's stdio, not the `mcp` client library (0.65 s of import per call)."""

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
import base64, hashlib, io, json, os, random, re, subprocess, sys, tomllib, urllib.request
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
IMAGE_BYTES = None  # ACP: the prompt's image block, decoded
ACP = FLAVOR == "copilot" and "--acp" in argv  # one process, sessions over JSON-RPC on stdio
SID = None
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
    # the per-job state: the rng seeded by the job (its run dir, or its ACP session), the role
    # and the classes read off the prompt
    global rng, ROLE, CLASSES
    digest = hashlib.md5(name.encode()).hexdigest()[:8]
    rng = random.Random(int(os.environ.get("FAKE_SEED", "0")) * 100003 + int(digest, 16))
    ROLE = ("labeler" if "label one location" in prompt else
            "judge" if "You judge a map" in prompt else None)
    m = re.search(r"Classes: (.+?), or unknown", prompt)
    CLASSES = [c.strip() for c in m.group(1).split(",")] if m else DEFAULT_CLASSES

if not ACP:
    bind(run_dir.name)
USAGE_CLAUDE = {"input_tokens": 1000, "output_tokens": 500,
                "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 4000}
USAGE_CODEX = {"input_tokens": 3000, "cached_input_tokens": 2000, "cache_write_input_tokens": 4000,
               "output_tokens": 500, "reasoning_output_tokens": 300}

OUT_LOCK = __import__("threading").Lock()
CALL_SEQ = 0
def emit(d):
    with OUT_LOCK:
        sys.stdout.write(json.dumps(d) + "\n"); sys.stdout.flush()

class Done(Exception):  # ACP: the prompt's response, or a JSON-RPC error
    pass

def acp_update(update):
    emit({"jsonrpc": "2.0", "method": "session/update",
          "params": {"sessionId": SID, "update": update}})

def usage_copilot(out_tokens):
    Path(opt("--usage-output-file")).write_text(json.dumps({"totalPremiumRequestCost": 1,
        "tokenDetails": {"input": {"tokenCount": 1000}, "output": {"tokenCount": out_tokens},
        "cache_read": {"tokenCount": 2000}, "cache_write": {"tokenCount": 4000}},
        "modelMetrics": {"gpt-6-astra": {"usage": {"reasoningTokens": 300}}}}))

def start():
    if ACP:
        return
    if FLAVOR == "codex":
        emit({"type": "thread.started", "thread_id": "fake"}); emit({"type": "turn.started"})
    elif FLAVOR == "copilot":
        emit({"type": "user.message", "data": {"content": prompt[:80]}})

def servers(status):
    if ACP:
        return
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
    global CALL_SEQ
    if ACP:
        CALL_SEQ += 1
        cid = f"call_{CALL_SEQ:08x}"
        acp_update({"sessionUpdate": "tool_call", "toolCallId": cid, "title": f"unit-{tool}",
                    "kind": "other", "status": "pending", "rawInput": args})
        return cid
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
    if ACP:
        acp_update({"sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "fake thinking"}})
        acp_update({"sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": body}})
        # as Copilot reports them: the answer's tokens apart from the thought tokens; the -p
        # fake's usage.json says the same (output 500, reasoning 300), so both transports bill alike
        usage = {"inputTokens": 3000, "outputTokens": 500, "thoughtTokens": 300,
                 "cachedReadTokens": 2000, "cachedWriteTokens": 4000}
        raise Done({"result": {"stopReason": "end_turn", "usage": usage}})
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
    if ACP:
        raise Done({"error": {"code": 429, "message": "rate limit exceeded"}})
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

def judge_read():  # Claude sees an attached image through Read; the other CLIs attach it
    if FLAVOR == "claude" and image and mcp_spec is None and mode != "noview":
        block = {"type": "tool_use", "name": "Read", "input": {"file_path": image}}
        emit({"type": "assistant", "message": {"content": [block]}})

def attached_png():  # the one image of a labeler without tools, as the CLI received it
    return IMAGE_BYTES if ACP else Path(image).read_bytes()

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

class Server:  # the unit MCP server over stdio: newline-delimited JSON-RPC, no client library
    def __init__(self, spec):
        env = {**os.environ, **(spec.get("env") or {})}
        cmd = [spec["command"], *spec.get("args", [])]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=sys.stderr, env=env, text=True)
        self.n = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": f"fake-{FLAVOR}", "version": "0"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params):
        self.n += 1
        self.send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("unit server closed the pipe")
            msg = json.loads(line)
            if msg.get("id") == self.n:  # skip notifications and anything not for us
                return unwrap(msg)

    def list_tools(self):
        return self.request("tools/list", {})["tools"]

    def call_tool(self, name, args):  # a ToolError comes back as content with isError
        r = self.request("tools/call", {"name": name, "arguments": args})
        return r["content"], not r.get("isError", False)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()

class HttpServer(Server):  # the run's unit server over streamable HTTP, one token per session
    def __init__(self, spec):
        self.url = spec["url"]
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "MCP-Protocol-Version": "2025-06-18"}
        # headers come as an ACP list [{name,value}], a Claude dict, or Codex http_headers
        raw = spec.get("headers") or spec.get("http_headers") or []
        pairs = raw.items() if isinstance(raw, dict) else ((h["name"], h["value"]) for h in raw)
        for name, value in pairs:
            self.headers[name] = value
        self.n = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "fake-acp", "version": "0"}})

    def send(self, msg):
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode(), headers=self.headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def request(self, method, params):
        self.n += 1
        body = self.send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        return unwrap(json.loads(body))

    def close(self):
        pass

def connect(spec):
    return HttpServer(spec) if "url" in spec else Server(spec)

def call(s, tool, args):
    cid = tool_event(tool, args)
    content, ok = s.call_tool(tool, args)
    text = "\n".join(c["text"] for c in content if c["type"] == "text")
    if ACP:
        shown = [{"type": "content", "content": {"type": "text", "text": text[:200]}}]
        acp_update({"sessionUpdate": "tool_call_update", "toolCallId": cid,
                    "status": "completed" if ok else "failed", "content": shown})
    return text, [c for c in content if c["type"] == "image"], ok

TASK_ID = re.compile(r"^(M\d{4,}) · ", re.M)
GRANTED = re.compile(r"^granted (M\d{4,})", re.M)
EXPLORE_LINE = re.compile(r"^(M\d{4,}) · explore · ", re.M)
SERVES = re.compile(r"Your location is now unit (\d+)")
LONLAT = re.compile(r"lon: (-?[\d.]+) · lat: (-?[\d.]+)")

def place(text):  # the lon and lat of the newest record line in a reply
    found = LONLAT.findall(text)
    return {"lon": float(found[-1][0]), "lat": float(found[-1][1])} if found else {}

def open_ids(text):  # only task lines start with an id; the prompt carries the open tasks
    section = text.split("# Open tasks", 1)[-1]
    return TASK_ID.findall(section), EXPLORE_LINE.findall(section)

def claim(s):
    ids, _ = open_ids(prompt)
    # The harness already shuffles the briefing per job. Session ids and tool-call ids must
    # not change either task preference or the seeded classification errors across transports.
    if not ids:
        return None, ""
    text, _, ok = call(s, "claim_task", {"tasks": ids[:5]})
    m = GRANTED.search(text) if ok else None
    return (m.group(1), text) if m else (None, "")

def explore(s):
    _, ids = open_ids(prompt)
    if not ids:
        return None, "", False
    text, _, ok = call(s, "claim_task", {"tasks": [ids[0]]})
    m = GRANTED.search(text) if ok else None
    if m is None:
        return None, "", False
    if m.group(1) not in ids:  # the explore task was taken: a plain site was granted instead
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
    s = connect(mcp_spec)
    try:
        listed = s.list_tools()
        tools = {t["name"] for t in listed}
        if wanted is not None:
            assert wanted <= tools, (wanted, tools)
        servers("connected")
        task, task_text, held = None, "", False
        if os.environ.get("FAKE_EXPLORE"):
            task, task_text, held = explore(s)
        if task is None and not held:
            task, task_text = claim(s)
        if task is None:
            return {}
        m = re.search(r"unit: (\d+)", task_text)  # errors depend on the site, not on the job
        if m:
            rng.seed(int(os.environ.get("FAKE_SEED", "0")) * 100003 + int(m.group(1)))
        where = place(task_text)
        imgs, texts = read_site(s, listed, where)
        review = None
        if f"{task} · review · " in task_text:
            seen = classify(base64.b64decode(imgs[0]["data"])) if imgs else "unknown"
            earlier = (re.search(r"label: ([^·\n]+)", task_text) or [None, ""])[1].strip()
            decision = "defend" if earlier == seen else "correct"
            args = {"decision": decision, "reason": f"fake saw {seen}"}
            text, _, ok = call(s, "review_mistake", args)
            assert ok, text
            review = decision
            if SERVES.search(text):  # defended and moved: read the new site
                imgs, texts = read_site(s, listed, place(text))
        post = os.environ.get("FAKE_NOTE")
        if post and (wanted is None or "write_memory" in wanted):
            note = f"- fake note from {run_dir.name}"
            call(s, "write_memory", {"text": note, "path": "1/2"})
        png = base64.b64decode(imgs[0]["data"]) if imgs else None
        return {"texts": texts, "png": png, "n_imgs": len(imgs), "task": task, "review": review}
    finally:
        s.close()

flaky = os.environ.get("FAKE_429_FILE")  # a start-time rate limit: nothing has started yet
if flaky and Path(flaky).exists() and int(Path(flaky).read_text() or "0") > 0:
    Path(flaky).write_text(str(int(Path(flaky).read_text()) - 1))
    sys.stderr.write('Error: Failed to load models\n\nError: 429 "too many requests"\n')
    sys.exit(1)

def dispatch():
    start()
    if mode == "sleep":
        import time; time.sleep(float(os.environ.get("FAKE_SLEEP", "5")))
        if ACP:
            finish({"label": "unknown", "confidence": "low", "reason": "fake slept"})
        sys.exit(0)
    if mode == "error":
        fail_rate_limit()
    if mode == "malformed":
        servers("connected"); judge_read(); finish({"label": 7})
    if mode == "mcpfail":
        fail_mcp()
    if mode == "blind":  # a valid answer without ever touching the unit server
        servers("connected")
        finish({"label": CLASSES[0], "confidence": "high", "reason": "fake guessed blind"})
    role_flow()

def acp_main():
    # `copilot --acp` as the pool drives it: initialize, sessions with an HTTP unit server, one
    # prompt per session run in turn, close
    global prompt, image, mcp_spec, SID, IMAGE_BYTES
    sessions = {}
    n = 0
    def reply(i, body): emit({"jsonrpc": "2.0", "id": i} | body)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        method, i, p = m.get("method"), m.get("id"), m.get("params") or {}
        if method == "initialize":
            caps = {"mcpCapabilities": {"http": True}, "promptCapabilities": {"image": True}}
            reply(i, {"result": {"protocolVersion": 1, "agentCapabilities": caps}})
        elif method == "session/new":
            n += 1
            sid = hashlib.md5(f"{n}{os.getpid()}".encode()).hexdigest()
            with (run_dir / "sessions.jsonl").open("a") as f:
                f.write(json.dumps({"sessionId": sid}) + "\n")
            delay = float(os.environ.get("FAKE_SESSION_DELAY", "0"))
            if delay:
                import time; time.sleep(delay)
            sessions[sid] = {"mcp": p.get("mcpServers") or [], "config": {}}
            reply(i, {"result": {"sessionId": sid}})
        elif method == "session/set_config_option":
            sessions[p["sessionId"]]["config"][p["configId"]] = p["value"]
            reply(i, {"result": {}})
        elif method == "session/close":
            sessions.pop(p.get("sessionId"), None)
            reply(i, {"result": {}})
        elif method == "session/prompt":
            SID = p["sessionId"]
            sess = sessions[SID]
            blocks = p.get("prompt") or []
            prompt = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            image = any(b.get("type") == "image" for b in blocks)
            data = next((b.get("data") for b in blocks if b.get("type") == "image"), None)
            IMAGE_BYTES = base64.b64decode(data) if data else None
            http = [x for x in sess["mcp"] if x.get("type") == "http" and x.get("name") == "unit"]
            mcp_spec = http[0] if http else None
            bind(SID)
            (run_dir / f"prompt-{SID[:8]}.json").write_text(json.dumps(
                {"prompt": prompt, "image": image, "mcp": mcp_spec is not None,
                 "config": sess["config"]}))
            try:
                dispatch()
                reply(i, {"error": {"code": -1, "message": "fake ended without an answer"}})
            except Done as d:
                reply(i, d.args[0])
        elif i is not None:
            reply(i, {"error": {"code": -32601, "message": f"unsupported: {method}"}})

def role_flow():
    if ROLE == "judge":
        servers("connected")
        judge_read()
        scores = json.loads(os.environ.get("FAKE_JUDGE_SCORES", "[5, 6, 7, 7, 7, 7, 7, 7]"))
        jc = counter.with_name("judge_calls.txt") if str(counter) != "/dev/null" else None
        j = len(jc.read_text().splitlines()) if jc and jc.exists() else 0
        if jc:
            with jc.open("a") as f:
                f.write("judge\n")
        idx = min(j, len(scores) - 1)
        listed = re.search(r"The views: (.*?)\. Every view", prompt)
        paths = re.findall(r'"([1-4/]*)"', listed.group(1)) if listed else []
        n_img = 1 if image else 0
        finish({"score": scores[idx],
                "improve": f"fake: label where the map speckles; saw {n_img} panels",
                "views": [{"path": p, "note": f"fake: speckle in view {p}"} for p in paths],
                "tasks": [{"task": "fake: find water the map misses", "path": ""}]
                if os.environ.get("FAKE_EXPLORE") else []})

    if ROLE != "labeler":
        sys.stderr.write("unknown role\n"); sys.exit(2)
    if mcp_spec is None and image:  # a labeler without tools: one attached image, no server
        servers("connected")
        judge_read()
        got = {"task": "patch", "review": None, "png": attached_png(), "n_imgs": 1,
               "texts": ["the attached image"]}
    else:
        got = session() if mcp_spec is not None else {}
    task, review, png = got.get("task"), got.get("review"), got.get("png")
    seen = classify(png) if png is not None else "unknown"
    err = float(os.environ.get("FAKE_ERROR", "0.1"))
    abstain = float(os.environ.get("FAKE_ABSTAIN", "0.05"))
    if task is None:
        finish({"label": "unknown", "confidence": "low", "reason": "no open task"})
    elif review is None and rng.random() < abstain:
        finish({"label": "unknown", "confidence": "low", "reason": "fake abstain"})
    elif review is None and rng.random() < err:
        wrong = rng.choice([c for c in CLASSES if c != seen])
        finish({"label": wrong, "confidence": "medium", "reason": "fake error"})
    else:
        tag = f"after {review}: " if review else ""
        reason = f"{tag}fake saw {seen} in {got['n_imgs']} images; {got['texts'][0][:40]}"
        finish({"label": seen, "confidence": "high", "reason": reason})

if ACP:
    acp_main()
else:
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
    """Fake CLI starts so far; `role="judge"` counts the judge's alone."""
    p = tmp_path / ("judge_calls.txt" if role == "judge" else "calls.txt")
    return len(p.read_text().splitlines()) if p.exists() else 0
