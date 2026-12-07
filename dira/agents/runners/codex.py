# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
from pathlib import Path

from dira.agents.runner import (
    MCP_NAME,
    Job,
    ParsedAttempt,
    startup_text,
)
from dira.agents.runners import Runner, effort_level
from dira.config import toml_value

EFFORT = {"max": "xhigh"}


class CodexRunner(Runner):
    name = "codex"
    exe = "codex"
    default_model = None
    prefix = f"mcp__{MCP_NAME}__"

    def prepare(self, job: Job) -> None:
        (job.run_dir / "schema.json").write_text(json.dumps(job.schema), encoding="utf-8")

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        run = job.run_dir
        cmd = [
            "codex",
            "exec",
            self.prompt(job),
            "--json",
            "--output-schema",
            str(run / "schema.json"),
        ]
        cmd += ["-o", str(run / "last.json")]
        cmd += ["--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"]
        cmd += ["--color", "never", "-C", str(cwd)]
        cmd += ["--sandbox", "read-only"]
        if model:
            cmd += ["-m", model]
        conf: dict[str, object] = {
            "approval_policy": "never",
            "model_reasoning_effort": effort_level(effort, EFFORT),
            "features.shell_tool": False,
            "web_search": "live" if job.web else "disabled",
            "hide_agent_reasoning": True,
        }
        if job.mcp is not None:
            conf |= {
                f"mcp_servers.{MCP_NAME}.startup_timeout_sec": 60,
                f"mcp_servers.{MCP_NAME}.tool_timeout_sec": 120,
                f"mcp_servers.{MCP_NAME}.required": True,
                f"mcp_servers.{MCP_NAME}.enabled_tools": list(job.tools),
                f"mcp_servers.{MCP_NAME}.default_tools_approval_mode": "approve",
                f"mcp_servers.{MCP_NAME}.url": job.mcp.url,
                f"mcp_servers.{MCP_NAME}.http_headers": dict(job.mcp.headers),
            }
        for k, v in conf.items():
            cmd += ["-c", f"{k}={toml_value(v)}"]
        if job.image is not None:
            cmd += ["-i", str(job.image)]
        return cmd

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> ParsedAttempt:
        p = ParsedAttempt(text=final_text(events))
        last = job.run_dir / "last.json"
        if last.exists():
            try:
                obj = json.loads(last.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                p.data = obj
            elif not p.text:
                p.text = last.read_text(encoding="utf-8")
        turns = [d for d in events if d.get("type") == "turn.completed"]
        if turns:
            u = turns[-1].get("usage") or {}
            cached = int(u.get("cached_input_tokens", 0) or 0)
            p.tokens["input"] = max(int(u.get("input_tokens", 0) or 0) - cached, 0)
            p.tokens["cache_read"] = cached
            p.tokens["cache_write"] = int(u.get("cache_write_input_tokens", 0) or 0)
            p.tokens["output"] = int(u.get("output_tokens", 0) or 0)
            p.tokens["reasoning"] = int(u.get("reasoning_output_tokens", 0) or 0)
        errors = " ".join(error_messages(events))
        if job.mcp is not None:
            p.tool_failure = mcp_failure(code, stderr, events, errors, bool(turns))
        started = any(d.get("type") == "turn.started" for d in events)
        p.startup = code != 0 and not started and startup_text(stderr, errors)
        return p


def final_text(events: list[dict]) -> str:
    text = ""
    for d in events:
        item = d.get("item") or {}
        if d.get("type") == "item.completed" and item.get("type") == "agent_message":
            t = item.get("text")
            if isinstance(t, str) and t.strip():
                text = t
    return text


def error_messages(events: list[dict]) -> list[str]:
    out = []
    for d in events:
        if d.get("type") == "error":
            out.append(str(d.get("message", "")))
        elif d.get("type") == "turn.failed":
            out.append(str((d.get("error") or {}).get("message", "")))
    return out


def mcp_failure(code: int, stderr: str, events: list[dict], errors: str, turned: bool) -> str:
    calls = [
        d.get("item") or {}
        for d in events
        if d.get("type") in ("item.completed", "item.updated")
        and (d.get("item") or {}).get("type") == "mcp_tool_call"
    ]
    if calls and not any(c.get("status") == "completed" for c in calls):
        return str(calls[-1].get("error") or "every unit tool call failed")[:200]
    text = f"{errors} {stderr}"
    if any(k in text for k in (MCP_NAME, "MCP", "mcp")) and (code != 0 or not turned):
        return text.strip()[-200:] or "unit server failed"
    if code != 0 and not turned:
        return f"exit {code} before a turn completed: {stderr.strip()[-160:]}"
    return ""
