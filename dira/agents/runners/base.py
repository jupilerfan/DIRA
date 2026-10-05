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

from dira.agents.runner import MCP_NAME, Job, Parsed, compose_prompt

EFFORTS = ("low", "medium", "high", "xhigh", "max")
_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-\d+)?")


class Runner:
    name: str = ""
    exe: str = ""
    default_model: str | None = None
    acp: bool = False  # runs jobs as sessions of one `--acp` process (`dira.agents.acp`)
    http_unit: bool = False  # reaches the run's HTTP unit server, not a stdio one per job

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

    def acp_command(
        self,
        log_dir: Path,
        model: str | None,
        effort: str,
        tools: tuple[str, ...] = (),
        web: bool = False,
    ) -> list[str]:
        """The run's one Agent Client Protocol process, for a runner with `acp`; `tools` are
        the unit tools its labeler sessions may call, `web` adds the CLI's web tools to every
        session."""
        raise NotImplementedError

    def env(self, job: Job) -> dict[str, str]:
        return {}

    def parse(
        self, job: Job, code: int, stderr: str, events: list[dict], model: str | None
    ) -> Parsed:
        raise NotImplementedError


def write_mcp_json(job: Job, kind: str, **extra) -> None:
    """The per-job unit server in the CLI's mcp.json dialect: an HTTP entry when the spec has a
    `url` (the shared server), else a stdio one launched by `command`/`args` (`kind` is its
    `type` value)."""
    if job.mcp is None:
        return
    if job.mcp.url is not None:
        spec: dict = {"type": "http", "url": job.mcp.url, "headers": dict(job.mcp.headers)}
    else:
        spec = {"type": kind, "command": job.mcp.command, "args": list(job.mcp.args), **extra}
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
