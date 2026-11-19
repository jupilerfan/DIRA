# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""GitHub Copilot CLI: `copilot -p`, MCP tools named `<server>-<tool>` on the run's HTTP tool
server, a JSONL event stream on stdout, tokens and premium requests in `--usage-output-file`, one
image per request. The CLI reports no cost in dollars.

The CLI has no switch that keeps the user's hooks, plugins and MCP servers out of a job, so each
job gets a scratch configuration folder of its own (`COPILOT_HOME`): nothing of the user's
`~/.copilot` loads, and the job's session is not saved in the user's history."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from dira.agents.runner import (
    MCP_NAME,
    TOKEN_KEYS,
    Job,
    ParsedAttempt,
    retryable_text,
    scratch_home,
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
TOKEN_ENV = ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")  # in the CLI's precedence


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
        env = {"COPILOT_AUTO_UPDATE": "false", "USE_TGREP": "false"}
        sign_in = own_home_sign_in(os.environ)
        if sign_in is not None:
            home = scratch_home(job.run_dir)
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            env |= {"COPILOT_HOME": str(home), **sign_in}
        return env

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


def user_home(environ: Mapping[str, str]) -> Path:
    """The user's own Copilot configuration folder."""
    return Path(environ.get("COPILOT_HOME") or Path.home() / ".copilot").expanduser()


def stored_token(config_json: Path) -> str | None:
    """The token `copilot login` stored for the account last signed in, or None when
    config.json holds none: the CLI keeps it in the system keychain where there is one."""
    try:
        text = config_json.read_text()
    except OSError:
        return None
    # the CLI heads the file with // comment lines
    body = "\n".join(x for x in text.splitlines() if not x.lstrip().startswith("//"))
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    tokens = data.get("copilotTokens") if isinstance(data, dict) else None
    if not isinstance(tokens, dict) or not tokens:
        return None
    last = data.get("lastLoggedInUser")
    last = last if isinstance(last, dict) else {}
    key = f"{last.get('host') or 'https://github.com'}:{last.get('login') or ''}"
    token = tokens.get(key) or (next(iter(tokens.values())) if len(tokens) == 1 else None)
    return token if isinstance(token, str) and token else None


def own_home_sign_in(environ: Mapping[str, str]) -> dict[str, str] | None:
    """The variables that sign in a CLI whose home is not the user's: none when a token variable
    the user set already does, else the stored token of their `copilot login`. None when DIRA
    can read neither (the token is in the system keychain): that job keeps the user's home."""
    named = [k for k in TOKEN_ENV if environ.get(k)]
    # in Codespaces the CLI prefers a stored sign-in to the GITHUB_TOKEN injected there
    injected = named == ["GITHUB_TOKEN"] and bool(environ.get("CODESPACES"))
    if named and not injected:
        return {}
    token = stored_token(user_home(environ) / "config.json")
    if token is not None:
        return {"COPILOT_GITHUB_TOKEN": token}
    return {} if named else None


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
