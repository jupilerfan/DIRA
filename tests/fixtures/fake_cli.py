# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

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

FLAVOR = "{flavor}"
VERSIONS = {versions}
argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print(VERSIONS[FLAVOR]); sys.exit(0)

def opt(flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default

DEFAULT_CLASSES = ["water", "forest", "field", "built"]

mode = os.environ.get("FAKE_MODE", "ok")
if mode == "dead":
    sys.exit("not logged in")
schema = None; out_file = None; image = None; mcp_spec = None; wanted = None
if FLAVOR == "copilot":
    prompt = sys.stdin.buffer.read().decode("utf-8")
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
    prompt = argv[1]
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
if FLAVOR == "copilot":
    sign_in = {k: os.environ.get(k) for k in ("COPILOT_HOME", "COPILOT_GITHUB_TOKEN")}
    (run_dir / "home.json").write_text(json.dumps(sign_in))
counter = Path(os.environ.get("FAKE_COUNTER", "/dev/null"))
if str(counter) != "/dev/null":
    with counter.open("a") as f:
        f.write(f"{os.getpid()}\n")
def bind(name):
    global rng, ROLE, CLASSES
    digest = hashlib.md5(name.encode()).hexdigest()[:8]
    rng = random.Random(int(os.environ.get("FAKE_SEED", "0")) * 100003 + int(digest, 16))
    ROLE = "labeler" if "# Your pick" in prompt else "asker"
    m = re.search(r"Every label is one of the classes: (.+?)\. ", prompt)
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
        "modelMetrics": {"gpt-6-astra": {"usage": {"outputTokens": out_tokens,
                                                   "reasoningTokens": 300}}}}))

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
        res["structured_output"] = obj
        emit(res)
    else:
        emit({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(obj)}})
        emit({"type": "turn.completed", "usage": USAGE_CODEX})
        out_file.write_text(json.dumps(obj))
    sys.exit(int(os.environ.get("FAKE_EXIT", "0")))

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
    finish({"summary": "The read tool is unavailable."}, text="I could not read.\n```json\n{}\n```")

def image_read():
    if FLAVOR == "claude" and image and mcp_spec is None:
        block = {"type": "tool_use", "name": "Read", "input": {"file_path": image}}
        emit({"type": "assistant", "message": {"content": [block]}})

HUES = [(40, 90, 200), (40, 160, 60), (200, 190, 80), (150, 150, 150)]

def classify(png: bytes) -> str:
    from PIL import Image
    import numpy as np
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    if a.shape[1] > 1.5 * a.shape[0]:
        a = a[:, : a.shape[1] // 2]
    red = (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] < 60)
    ys, xs = np.nonzero(red)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (a.shape[0] // 2, a.shape[1] // 2)
    px = a[cy - 2:cy + 3, cx - 2:cx + 3].reshape(-1, 3)
    px = px[~((px[:, 0] > 200) & (px[:, 1] < 60) & (px[:, 2] < 60))]
    col = px.mean(0) if len(px) else a[cy, cx]
    d = [sum((c - h) ** 2 for c, h in zip(col, hue)) for hue in HUES]
    return CLASSES[d.index(min(d)) % len(CLASSES)]

def unwrap(msg):
    if "error" in msg:
        raise RuntimeError(json.dumps(msg["error"]))
    return msg["result"]

class Server:
    def __init__(self, spec):
        self.url = spec["url"]
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "MCP-Protocol-Version": "2025-06-18"}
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

    def call_tool(self, name, args):
        r = self.request("tools/call", {"name": name, "arguments": args})
        return r["content"], not r.get("isError", False)

def call(s, tool, args):
    tool_event(tool, args)
    content, ok = s.call_tool(tool, args)
    text = "\n".join(c["text"] for c in content if c["type"] == "text")
    return text, [c for c in content if c["type"] == "image"], ok

def session():
    s = Server(mcp_spec)
    listed = s.list_tools()
    tools = {t["name"] for t in listed}
    if wanted is not None:
        assert wanted <= tools, (wanted, tools)
    servers("connected")
    text, imgs, ok = call(s, "read", {})
    assert ok and imgs, text
    seen = classify(base64.b64decode(imgs[0]["data"]))
    earlier, _, _ = call(s, "read", {"dataset": "labels"})
    if os.environ.get("FAKE_NOTE"):
        text, _, ok = call(s, "draw", {"labels": [{"note": f"fake note from {run_dir.name}"}]})
        assert ok, text
    return s, seen, earlier

def label(s, seen):
    if os.environ.get("FAKE_DRAW"):
        call(s, "draw", {"labels": json.loads(os.environ["FAKE_DRAW"])[run_dir.name]})
        return "its FAKE_DRAW items"
    mode = os.environ.get("FAKE_SHAPE", "point")
    err = float(os.environ.get("FAKE_ERROR", "0.1"))
    cls = rng.choice([c for c in CLASSES if c != seen]) if rng.random() < err else seen
    if os.environ.get("FAKE_MISS"):
        shape = [22, 22]
    elif mode == "polygon":
        shape = [[197, 197], [251, 197], [251, 251], [197, 251]]
    else:
        shape = [224, 224]
    text, _, ok = call(s, "draw", {"labels": [{"shape": shape, "label": cls}]})
    assert ok, text
    return cls

def take_429(flaky):
    for k in range(int(Path(flaky).read_text())):
        try:
            os.close(os.open(f"{flaky}.{k}", os.O_CREAT | os.O_EXCL))
            return True
        except FileExistsError:
            continue
    return False

flaky = os.environ.get("FAKE_429_FILE")
if flaky and take_429(flaky):
    sys.stderr.write('Error: Failed to load models\n\nError: 429 "too many requests"\n')
    sys.exit(1)

def dispatch():
    start()
    if mode == "sleep":
        import signal, time
        if os.environ.get("FAKE_IGNORE_TERM"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(float(os.environ.get("FAKE_SLEEP", "5")))
        sys.exit(0)
    if mode == "error":
        fail_rate_limit()
    if mode == "malformed":
        servers("connected"); image_read(); finish({"label": 7})
    if mode == "mcpfail":
        fail_mcp()
    if mode == "blind":
        servers("connected")
        finish({"summary": "fake guessed blind"})
    role_flow()

def role_flow():
    if ROLE == "asker":
        servers("connected")
        image_read()
        ac = counter.with_name("ask_calls.txt") if str(counter) != "/dev/null" else None
        if ac:
            with ac.open("a") as f:
                f.write("ask\n")
        finish(json.loads(os.environ.get("FAKE_ASK", "{}")))
    s, seen, earlier = session()
    cls = label(s, seen)
    again = "again: " if "labels: 0 in" not in earlier else ""
    finish({"summary": f"{again}fake saw {seen}, labeled {cls}"})

dispatch()
"""


def install(
    tmp_path: Path, setenv: Callable[[str, str], None], cli: str = "copilot", **env: str
) -> Path:
    if cli not in CLIS:
        raise ValueError(f"unknown cli {cli!r}")
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    script = SCRIPT.replace("{versions}", repr(VERSIONS)).replace("{flavor}", cli)
    if os.name == "nt":
        exe = native_exe(bindir, cli, script.replace("{python}", "python"))
    else:
        exe = bindir / cli
        exe.write_text(script.replace("{python}", sys.executable), encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    setenv("FAKE_COUNTER", str(tmp_path / "calls.txt"))
    for k, v in env.items():
        setenv(k, v)
    return exe


def native_exe(bindir: Path, name: str, script: str) -> Path:
    # a .cmd shim would mangle newlines, % and quotes in the arguments
    from distlib.scripts import ScriptMaker

    src = bindir / ".src"
    src.mkdir(exist_ok=True)
    (src / f"{name}.py").write_text(script, encoding="utf-8")
    maker = ScriptMaker(str(src), str(bindir))
    maker.executable = sys.executable
    maker.clobber = True
    (made,) = maker.make(f"{name}.py")
    return Path(made)


def calls(tmp_path: Path, role: str = "") -> int:
    p = tmp_path / ("ask_calls.txt" if role == "ask" else "calls.txt")
    return len(p.read_text().splitlines()) if p.exists() else 0
