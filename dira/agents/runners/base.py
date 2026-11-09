# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""What a coding CLI adapter provides: the command line, its config files, and how to read the
answer, the usage and the failures back out of the run directory."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from dira.agents.runner import MCP_NAME, Job, ParsedAttempt, compose_prompt

EFFORTS = ("low", "medium", "high", "xhigh", "max")
_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-\d+)?")


class Runner:
    name: str = ""
    exe: str = ""
    default_model: str | None = None

    def available(self) -> str | None:
        """The installed version, or None when the CLI is not on PATH."""
        path = shutil.which(self.exe)
        return version_of(path) if path else None

    def namespaced(self, tool: str) -> str:
        return tool

    def prompt(self, job: Job) -> str:
        return compose_prompt(job.prompt, job.schema)

    def prepare(self, job: Job) -> None:
        """Write the config files the command line points at (mcp.json, schema.json, ...)."""

    def command(self, job: Job, model: str | None, effort: str, cwd: Path) -> list[str]:
        raise NotImplementedError

    def env(self, job: Job) -> dict[str, str]:
        return {}

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> ParsedAttempt:
        raise NotImplementedError


def write_mcp_json(job: Job, **extra) -> None:
    """The job's tool server in the CLI's mcp.json dialect: the run's HTTP server."""
    if job.mcp is None:
        return
    spec = {"type": "http", "url": job.mcp.url, "headers": dict(job.mcp.headers), **extra}
    (job.run_dir / "mcp.json").write_text(json.dumps({"mcpServers": {MCP_NAME: spec}}, indent=1))


def version_of(path: str) -> str | None:
    try:
        out = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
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
