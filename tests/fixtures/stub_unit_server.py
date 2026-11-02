# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A stand-in for the run's HTTP tool server in runner tests: plain JSON-RPC over HTTP, the tools
a labeler calls (read_memory, claim_task, read, write_memory), a tools.jsonl log in the run dir
the job's `X-Dira-Session` token names, no dataset behind it. `read` with a buffer returns a
water-blue chip with the red frame the fake CLIs classify."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DIGEST = (
    "# Brief\nA stub.\n\n# Open tasks (1); claim with `claim_task`\n"
    "M0001 · label · unit: 5 · tile: r0c0 · path: 1/1\n\n# Notes (0)\n"
)
TOOLS = [
    {
        "name": "read_memory",
        "description": "The shared spatial memory.",
        "params": {"path": "string"},
    },
    {
        "name": "claim_task",
        "description": "Claim one task.",
        "params": {"tasks": "array", "x": "number", "y": "number"},
    },
    {
        "name": "read",
        "description": "Imagery at the claimed unit. Its square is 10 m across; outlined in red.",
        "params": {"path": "string", "buffer": "number"},
    },
    {
        "name": "write_memory",
        "description": "Leave a note.",
        "params": {"text": "string", "path": "string"},
    },
]


def chip() -> str:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (64, 64), (40, 90, 200))
    ImageDraw.Draw(im).rectangle([28, 28, 36, 36], outline=(255, 0, 0), width=2)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def schema(params) -> dict:
    return {"type": "object", "properties": {k: {"type": v} for k, v in params.items()}}


def call(name, args, png) -> list[dict]:
    if name == "read_memory":
        return [{"type": "text", "text": DIGEST}]
    if name == "claim_task":
        return [{"type": "text", "text": "granted M0001 · label · unit: 5 · tile: r0c0"}]
    if name == "read":
        if args.get("buffer") is None:
            return [
                {"type": "text", "text": "band  mean  n_px\nr  40  100\ng  90  100\nb  200  100"}
            ]
        return [
            {"type": "text", "text": f"{2 * float(args['buffer']):g} m across, true color."},
            {"type": "image", "data": png, "mimeType": "image/png"},
        ]
    return [{"type": "text", "text": f"{name}: ok"}]


def answer(msg: dict, log: Path | None, png: str) -> dict:
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        result = {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "unit", "version": "stub"},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "inputSchema": schema(t["params"]),
                }
                for t in TOOLS
            ]
        }
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        content = call(name, args, png)
        if log is not None:
            rec = {"t": round(time.time(), 3), "tool": name, "args": args, "ok": True}
            rec["n_images"] = sum(1 for c in content if c["type"] == "image")
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        result = {"content": content, "isError": False}
    else:
        result = {}
    return {"jsonrpc": "2.0", "id": msg.get("id"), "result": result}


class Stub:
    """The stub on a free port of 127.0.0.1; `bind(token, run_dir)` names a job's log."""

    def __init__(self):
        self.jobs: dict[str, Path] = {}
        png = chip()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                run_dir = stub.jobs.get(str(self.headers.get("X-Dira-Session")))
                log = run_dir / "tools.jsonl" if run_dir else None
                body = json.dumps(answer(msg, log, png)).encode() if "id" in msg else b""
                self.send_response(200 if body else 202)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def bind(self, token: str, run_dir: Path) -> None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        self.jobs[token] = Path(run_dir)

    def close(self) -> None:
        self.server.shutdown()
