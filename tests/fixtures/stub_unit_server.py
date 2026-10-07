# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A stand-in for `dira.agents.unit_server` in runner tests: raw JSON-RPC over stdio, the tools a
labeler calls (read_memory, claim_task, read, write_memory, review_mistake), a tools.jsonl log
in --run-dir, no dataset behind it. `read` with a buffer returns a water-blue chip with the red
frame the fake CLIs classify."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

DIGEST = (
    "# Brief\nA stub.\n\n# Open tasks (1); claim with `claim_task`\n"
    "M0001 · seed · unit: 5 · tile: r0c0 · path: 1/1\n\n# Notes (0)\n"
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
        "description": "Imagery at the claimed unit; the 10 m square to label outlined in red.",
        "params": {"path": "string", "buffer": "number"},
    },
    {
        "name": "write_memory",
        "description": "Leave a note.",
        "params": {"text": "string", "path": "string"},
    },
    {
        "name": "review_mistake",
        "description": "Your verdict.",
        "params": {"decision": "string", "reason": "string"},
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
        return [{"type": "text", "text": "granted M0001 · seed · unit: 5 · tile: r0c0"}]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project")
    ap.add_argument("--run-dir")
    ap.add_argument("--unit")
    a = ap.parse_args()
    log = Path(a.run_dir) / "tools.jsonl" if a.run_dir else None
    png = chip()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if "id" not in msg:
            continue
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
        out.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
