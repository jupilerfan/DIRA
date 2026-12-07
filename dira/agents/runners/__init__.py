# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from dira.agents.runner import MCP_NAME, Job, ParsedAttempt, compose_prompt

ORDER = ("copilot", "claude", "codex")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-\d+)?")


class Runner:
    name: str = ""
    exe: str = ""
    default_model: str | None = None
    prefix: str = ""

    def prompt(self, job: Job) -> str:
        return compose_prompt(job.prompt, job.schema)

    def prepare(self, job: Job) -> None:
        pass

    def stdin(self, job: Job) -> bytes | None:
        return None

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        raise NotImplementedError

    def env(self, job: Job) -> dict[str, str]:
        return {}

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> ParsedAttempt:
        raise NotImplementedError


def write_mcp_json(job: Job, **extra) -> None:
    if job.mcp is None:
        return
    spec = {"type": "http", "url": job.mcp.url, "headers": dict(job.mcp.headers), **extra}
    (job.run_dir / "mcp.json").write_text(
        json.dumps({"mcpServers": {MCP_NAME: spec}}, indent=1), encoding="utf-8"
    )


def version_of(path: str) -> str | None:
    try:
        out = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            env={**os.environ, "COPILOT_AUTO_UPDATE": "false", "DISABLE_AUTOUPDATER": "1"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    m = _VERSION.search(out.stdout + out.stderr)
    return m.group(0) if m else None


def effort_level(effort: str, table: dict[str, str] | None = None) -> str:
    e = effort if effort in EFFORTS else "high"
    return (table or {}).get(e, e)


def get(name: str) -> Runner:
    from dira.agents.runners.claude import ClaudeRunner
    from dira.agents.runners.codex import CodexRunner
    from dira.agents.runners.copilot import CopilotRunner

    registry: dict[str, type[Runner]] = {
        "copilot": CopilotRunner,
        "claude": ClaudeRunner,
        "codex": CodexRunner,
    }
    if name not in registry:
        raise ValueError(f"unknown runner {name!r}; one of {', '.join(ORDER)}")
    return registry[name]()


def find(name: str) -> str | None:
    # on Windows only a native .exe: a .cmd shim mangles a multi-line prompt argument
    return shutil.which(get(name).exe + (".exe" if os.name == "nt" else ""))


@functools.lru_cache(maxsize=1)
def detect() -> tuple[dict, ...]:
    found = []
    for name in ORDER:
        path = find(name)
        version = version_of(path) if path else None
        if version is None:
            continue
        model = get(name).default_model
        found.append({"name": name, "path": path, "version": version, "default_model": model})
    return tuple(found)


def default_name() -> str:
    found = detect()
    return found[0]["name"] if found else ORDER[0]
