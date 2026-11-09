# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""GitHub Copilot CLI: `copilot -p`, MCP tools named `<server>-<tool>` on the run's HTTP tool
server, a JSONL event stream on stdout, tokens and premium requests in `--usage-output-file`, one
image per request. The CLI reports no cost in dollars."""

from __future__ import annotations

import json
from pathlib import Path

from dira.agents.runner import (
    MCP_NAME,
    TOKEN_KEYS,
    Job,
    ParsedAttempt,
    retryable_text,
    startup_text,
)
from dira.agents.runners.base import Runner, effort_level, write_mcp_json

# web search is the built-in GitHub MCP server's one tool; web_fetch is the CLI's own
WEB_TOOLS = ("web_search", "web_fetch")


# built-in MCPs stay on for `web_search`, off without the web; `--available-tools` hides the
# rest of them
WEB_FLAGS = ["--allow-tool", "github-mcp-server", "--allow-tool", "web_fetch", "--allow-all-urls"]
# An empty `--available-tools` leaves every built-in tool on, and a name no tool has leaves
# none. Copilot has no documented way to turn all tools off:
# https://github.com/github/copilot-cli/issues/5306
NO_TOOLS = "dira-none"


class CopilotRunner(Runner):
    name = "copilot"
    exe = "copilot"
    default_model = "gpt-6-astra"

    def namespaced(self, tool: str) -> str:
        return f"{MCP_NAME}-{tool}"

    def prepare(self, job: Job) -> None:
        write_mcp_json(job, tools=["*"])

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        run = job.run_dir
        cmd = ["copilot", "-p", self.prompt(job)]
        if model:
            cmd += ["--model", model]
        cmd += ["--reasoning-effort", effort_level(effort)]
        # only the tool server's tools run unasked; anything else is denied, nobody to ask
        cmd += ["--output-format", "json", "--allow-tool", MCP_NAME, "--no-ask-user"]
        # the DIRA server from the user's .mcp.json: sub-agents never need it
        cmd += WEB_FLAGS if job.web else ["--disable-builtin-mcps"]
        cmd += ["--disable-mcp-server", "dira"]
        cmd += ["--no-custom-instructions", "--no-auto-update"]
        cmd += ["--log-dir", str(run), "--usage-output-file", str(run / "usage.json")]
        cmd += ["--available-tools", *(self.tool_list(job.tools, job.web) or [NO_TOOLS])]
        if job.mcp is not None:
            cmd += ["--additional-mcp-config", f"@{run / 'mcp.json'}"]
        if job.image is not None:
            cmd += ["--attachment", str(job.image)]
        return cmd

    def tool_list(self, tools: tuple[str, ...], web: bool) -> list[str]:
        return [self.namespaced(t) for t in tools] + (list(WEB_TOOLS) if web else [])

    def env(self, job: Job) -> dict[str, str]:
        return {"COPILOT_AUTO_UPDATE": "false", "USE_TGREP": "false"}

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> ParsedAttempt:
        p = ParsedAttempt(text=final_text(events))
        p.tokens, p.premium_requests = read_usage(job.run_dir, events)
        if job.mcp is not None:
            p.tool_failure = mcp_failure(events)
        errors = " ".join(
            str((d.get("data") or {}).get("message", ""))
            for d in events
            if d.get("type") in ("session.error", "model.call_failure")
        )
        p.retryable = retryable_text(stderr, p.text, errors)
        p.startup = p.text == "" and startup_text(stderr)
        return p


def final_text(events: list[dict]) -> str:
    text = ""
    for d in events:
        if d.get("type") == "assistant.message":
            c = (d.get("data") or {}).get("content")
            if isinstance(c, str) and c.strip():
                text = c
    return text


def mcp_failure(events: list[dict]) -> str:
    """The unit server's connection error from the event stream, or ""."""
    for d in events:
        data = d.get("data") or {}
        if (
            d.get("type") == "session.mcp_server_status_changed"
            and data.get("serverName") == MCP_NAME
            and data.get("status") == "failed"
        ):
            return str(data.get("error") or "unit server failed")
    return ""


def read_usage(run_dir: Path, events: list[dict]) -> tuple[dict, int]:
    """Tokens (output includes reasoning) and premium requests from usage.json, else from the
    `assistant.usage` events."""
    try:
        u = json.loads((run_dir / "usage.json").read_text())
    except (OSError, json.JSONDecodeError):
        u = {}
    tokens = dict.fromkeys(TOKEN_KEYS, 0)
    td = u.get("tokenDetails") or {}
    if td:
        for k in ("input", "output", "cache_read", "cache_write"):
            tokens[k] = int((td.get(k) or {}).get("tokenCount", 0) or 0)
        tokens["reasoning"] = sum(
            int((m.get("usage") or {}).get("reasoningTokens", 0) or 0)
            for m in (u.get("modelMetrics") or {}).values()
        )
    else:
        for d in events:
            if d.get("type") != "assistant.usage":
                continue
            data = d.get("data") or {}
            tokens["input"] += int(data.get("inputTokens", 0) or 0)
            tokens["output"] += int(data.get("outputTokens", 0) or 0)
            tokens["cache_read"] += int(data.get("cacheReadTokens", 0) or 0)
            tokens["cache_write"] += int(data.get("cacheWriteTokens", 0) or 0)
            tokens["reasoning"] += int(data.get("reasoningTokens", 0) or 0)
    tokens["output"] += tokens["reasoning"]  # Copilot reports reasoning apart from output
    requests = int(u.get("totalPremiumRequestCost", 0) or 0)
    # a job billed in AI credits instead of premium requests counts as one request
    if requests == 0 and int(u.get("totalNanoAiu", 0) or 0) > 0:
        requests = 1
    return tokens, requests
