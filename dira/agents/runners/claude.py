# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Claude Code: `claude -p` with a stream-json transcript, native structured output through
`--json-schema`, MCP tools named `mcp__<server>__<tool>`; the judge reads its sheet with `Read`;
`WebSearch` and `WebFetch` when the job may use the web."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dira.agents.runner import (
    MCP_NAME,
    Job,
    Parsed,
    compose_prompt,
    price,
    retryable_text,
    startup_text,
)
from dira.agents.runners.base import Runner, effort_level, write_mcp_json

WEB_TOOLS = ("WebSearch", "WebFetch")


class ClaudeRunner(Runner):
    name = "claude"
    exe = "claude"
    default_model = "sonnet"
    http_unit = True

    def namespaced(self, tool: str) -> str:
        return f"mcp__{MCP_NAME}__{tool}"

    def prompt(self, job: Job) -> str:
        body = compose_prompt(job.prompt, job.schema)
        if job.image is None:
            return body
        tail = "" if job.web else "; it is the only evidence"
        return f"Read {job.image} first{tail}.\n\n{body}"

    def prepare(self, job: Job) -> None:
        write_mcp_json(job, "stdio")

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        run = job.run_dir
        cmd = ["claude", "-p", self.prompt(job)]
        if model:
            cmd += ["--model", model]
        cmd += ["--effort", effort_level(effort)]
        cmd += ["--output-format", "stream-json", "--verbose"]
        cmd += ["--json-schema", json.dumps(job.schema)]
        cmd += ["--no-session-persistence", "--disable-slash-commands"]
        cmd += ["--permission-mode", "dontAsk", "--permission-prompts", "none"]
        if os.environ.get("ANTHROPIC_API_KEY"):  # --bare reads only the API key, never OAuth
            cmd += ["--bare"]
        cmd += ["--strict-mcp-config"]
        web = list(WEB_TOOLS) if job.web else []
        tools, allowed = web, web
        if job.mcp is not None:
            cmd += ["--mcp-config", str(run / "mcp.json")]
            allowed = [*web, f"mcp__{MCP_NAME}__*"]
        elif job.image is not None:
            tools = ["Read", *web]
            cmd += ["--add-dir", str(Path(job.image).parent)]
        cmd += ["--tools", ",".join(tools)]
        if allowed:
            cmd += ["--allowedTools", ",".join(allowed)]
        return cmd

    def env(self, job: Job) -> dict[str, str]:
        return {"MCP_TIMEOUT": "60000", "MCP_TOOL_TIMEOUT": "120000", "DISABLE_AUTOUPDATER": "1"}

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> Parsed:
        p = Parsed()
        result = next((d for d in reversed(events) if d.get("type") == "result"), None)
        if result is not None:
            p.text = str(result.get("result") or "")
            so = result.get("structured_output")
            if isinstance(so, dict) and result.get("subtype") == "success":
                p.data = so
            u = result.get("usage") or {}
            p.tokens["input"] = int(u.get("input_tokens", 0) or 0)
            p.tokens["output"] = int(u.get("output_tokens", 0) or 0)
            p.tokens["cache_read"] = int(u.get("cache_read_input_tokens", 0) or 0)
            p.tokens["cache_write"] = int(u.get("cache_creation_input_tokens", 0) or 0)
            cost = result.get("total_cost_usd")
            p.cost_usd = float(cost) if isinstance(cost, (int, float)) else price(p.tokens, model)
        answered = result is not None and not result.get("is_error")
        if job.mcp is not None and (answered or code == 0):
            p.tool_failure = mcp_failure(events)
        elif job.mcp is None and job.image is not None and answered and not read_sheet(events):
            p.tool_failure = "never read the attached image"
        retries = " ".join(
            str(d.get("error", ""))
            for d in events
            if d.get("type") == "system" and d.get("subtype") == "api_retry"
        )
        p.retryable = retryable_text(stderr, p.text, retries) or "server_error" in retries
        p.startup = result is None and code != 0 and startup_text(stderr)
        return p


def mcp_failure(events: list[dict]) -> str:
    for d in events:
        if d.get("type") != "system" or d.get("subtype") != "init":
            continue
        errors = d.get("mcp_server_errors") or []
        for s in d.get("mcp_servers") or []:
            if s.get("name") == MCP_NAME and s.get("status") not in ("connected", "pending"):
                return f"status {s.get('status')}: {' '.join(map(str, errors)) or 'unit server'}"
        if errors:
            return " ".join(map(str, errors))[:200]
        return ""
    return "no session init"


def read_sheet(events: list[dict]) -> bool:
    for d in events:
        if d.get("type") != "assistant":
            continue
        content = (d.get("message") or {}).get("content") or []
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                if block.get("name") == "Read":
                    return True
    return False
