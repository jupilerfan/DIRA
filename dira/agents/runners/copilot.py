# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""GitHub Copilot CLI: `copilot -p`, MCP tools named `<server>-<tool>`, a JSONL event stream on
stdout, tokens and premium requests in `--usage-output-file`, one image per request; or, the
default, sessions of one `copilot --acp` process (`dira.agents.acp`), whose stream is the
protocol's `session/update` notifications and a `result` line with the prompt's usage."""

from __future__ import annotations

import json
from pathlib import Path

from dira.agents.runner import (
    MCP_NAME,
    TOKEN_KEYS,
    Job,
    Parsed,
    price,
    retryable_text,
    startup_text,
)
from dira.agents.runners.base import Runner, effort_level, write_mcp_json

# web search is the built-in GitHub MCP server's one tool; web_fetch is the CLI's own
WEB_TOOLS = ("web_search", "web_fetch")


def web_flags(web: bool) -> list[str]:
    """Built-in MCPs stay on for `web_search`; `--available-tools` hides the rest of them."""
    if not web:
        return ["--disable-builtin-mcps"]
    return ["--allow-tool", "github-mcp-server", "--allow-tool", "web_fetch", "--allow-all-urls"]


class CopilotRunner(Runner):
    name = "copilot"
    exe = "copilot"
    default_model = "gpt-6-astra"
    acp = True

    def namespaced(self, tool: str) -> str:
        return f"{MCP_NAME}-{tool}"

    def prepare(self, job: Job) -> None:
        write_mcp_json(job, "local", tools=["*"])

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        run = job.run_dir
        cmd = ["copilot", "-p", self.prompt(job)]
        if model:
            cmd += ["--model", model]
        cmd += ["--reasoning-effort", effort_level(effort)]
        # only the unit server's tools run unasked; anything else is denied, nobody to ask
        cmd += ["--output-format", "json", "--allow-tool", MCP_NAME, "--no-ask-user"]
        # the head-agent server from the user's .mcp.json: sub-agents never need it
        cmd += [*web_flags(job.web), "--disable-mcp-server", "dira"]
        cmd += ["--no-custom-instructions", "--no-auto-update"]
        cmd += ["--log-dir", str(run), "--usage-output-file", str(run / "usage.json")]
        cmd += ["--available-tools", *self.tool_list(job.tools, job.web)]
        if job.mcp is not None:
            cmd += ["--additional-mcp-config", f"@{run / 'mcp.json'}"]
        if job.image is not None:
            cmd += ["--attachment", str(job.image)]
        return cmd

    def acp_command(
        self,
        log_dir: Path,
        model: str | None,
        effort: str,
        tools: tuple[str, ...] = (),
        web: bool = False,
    ) -> list[str]:
        """The run's one process; model and effort are set again per session."""
        cmd = ["copilot", "--acp", "--allow-tool", MCP_NAME]
        if model:
            cmd += ["--model", model]
        cmd += ["--reasoning-effort", effort_level(effort)]
        cmd += [*web_flags(web), "--disable-mcp-server", "dira"]
        cmd += ["--no-custom-instructions", "--no-auto-update", "--log-dir", str(log_dir)]
        cmd += ["--available-tools", *self.tool_list(tools, web)]
        return cmd

    def tool_list(self, tools: tuple[str, ...], web: bool) -> list[str]:
        out = [self.namespaced(t) for t in tools] + (list(WEB_TOOLS) if web else [])
        return out or ["none"]

    def env(self, job: Job) -> dict[str, str]:
        return {"COPILOT_AUTO_UPDATE": "false", "USE_TGREP": "false"}

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> Parsed:
        if is_acp(events):
            return parse_acp(job, code, stderr, events, model)
        p = Parsed(text=final_text(events))
        p.tokens, p.premium_requests = read_usage(job.run_dir, events)
        p.cost_usd = price(p.tokens, model)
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


INFO_CHUNKS = ("Info: Disabled tools", "Info: Unknown tool name")  # the CLI's own notices


def is_acp(events: list[dict]) -> bool:
    return any(d.get("method") == "session/update" or "acp" in d for d in events)


def updates(events: list[dict]) -> list[dict]:
    """The `session/update` payloads of an ACP stream, in order."""
    out = []
    for d in events:
        if d.get("method") == "session/update":
            u = (d.get("params") or {}).get("update")
            if isinstance(u, dict):
                out.append(u)
    return out


def acp_text(events: list[dict]) -> str:
    """The agent's message chunks joined, the CLI's own notices left out."""
    parts: list[str] = []
    for u in updates(events):
        if u.get("sessionUpdate") != "agent_message_chunk":
            continue
        text = str((u.get("content") or {}).get("text") or "")
        if text.startswith(INFO_CHUNKS):
            continue
        parts.append(text)
    return "".join(parts)


def parse_acp(job: Job, code: int, stderr: str, events: list[dict], model: str | None) -> Parsed:
    p = Parsed(text=acp_text(events))
    result = next((d for d in reversed(events) if d.get("type") == "result"), None) or {}
    u = (result.get("acp") or {}).get("usage") or {}
    if u:
        cached = int(u.get("cachedReadTokens", 0) or 0)
        p.tokens["input"] = max(int(u.get("inputTokens", 0) or 0) - cached, 0)
        p.tokens["cache_read"] = cached
        p.tokens["cache_write"] = int(u.get("cachedWriteTokens", 0) or 0)
        p.tokens["reasoning"] = int(u.get("thoughtTokens", 0) or 0)
        # Copilot reports reasoning apart from output; billed as output, as `read_usage` does
        p.tokens["output"] = int(u.get("outputTokens", 0) or 0) + p.tokens["reasoning"]
        p.premium_requests = 1  # one prompt is one premium request, whatever its turns
    p.cost_usd = price(p.tokens, model)
    error = str(result.get("error") or "")
    p.retryable = retryable_text(stderr, p.text, error)
    # no prompt was sent (the process or session/new failed): a rate limit there is a
    # start-time one and backs off longer; one during the prompt is an ordinary retry
    p.startup = result.get("stage") == "session" and startup_text(stderr, error)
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
