# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run one headless sub-agent job through the user's coding CLI (`dira.agents.runners`).

Every job owns a run directory: prompt.md, the runner's config files, cc.jsonl, cc.err,
result.json. A finished result.json is never rerun. The CLI runs from an empty scratch cwd
outside any repository so it loads no workspace instructions or MCP servers; every path on its
command line is absolute. A CLI without a switch for the user's own setup also gets a scratch
configuration folder (`scratch_home`). A labeler whose tool server never logged a call has
answered blind, and that answer is never a label. A job's cost is what its CLI reports; DIRA
keeps no prices.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dira.core import write_atomic

if TYPE_CHECKING:
    from dira.agents.runners.base import Runner

MCP_NAME = "unit"
TOKEN_KEYS = ("input", "output", "cache_read", "cache_write", "reasoning")
RETRYABLE = ("rate", "overloaded", "529", "No such tool", "429", "too many requests")
# CLIs list models at startup; ~100 simultaneous starts get 429 there. Back off and retry.
STARTUP = ("429", "too many requests", "Failed to load models")
STARTUP_ATTEMPTS = 5
BACKOFF_S = 3.0  # start-time rate limits: exponential from here
RETRY_SLEEP_S = 2.0  # any other retry
LIVE: set[int] = set()  # process groups of running CLIs, for `kill_live`
KILLED: set[int] = set()  # groups `kill_live` stopped: their jobs end without a retry
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class McpSpec:
    """A job's tool server: the run's streamable-HTTP server at `url`, the job named by
    `headers`; each runner writes it in its own config format."""

    url: str
    headers: tuple[tuple[str, str], ...] = ()


@dataclass
class Job:
    prompt: str
    run_dir: Path
    schema: dict
    mcp: McpSpec | None = None
    tools: tuple[str, ...] = ()
    image: Path | None = None  # one image the agent reads, for a job without tools
    web: bool = True  # the CLI's own web search and fetch


@dataclass
class AgentJobResult:
    ok: bool
    data: dict | None
    cost_usd: float | None = None  # None: the CLI reported no cost
    premium_requests: int = 0
    tokens: dict = field(default_factory=lambda: dict.fromkeys(TOKEN_KEYS, 0))
    wall_s: float = 0.0
    attempts: int = 0
    note: str = ""
    t_start: float = 0.0  # Popen of the first attempt
    t_end: float = 0.0
    runner: str = ""
    model: str = ""


@dataclass
class ParsedAttempt:
    """One attempt as the runner read it from the CLI's stream and side files."""

    text: str = ""
    data: dict | None = None  # a structured answer the CLI produced natively
    tokens: dict = field(default_factory=lambda: dict.fromkeys(TOKEN_KEYS, 0))
    cost_usd: float | None = None
    premium_requests: int = 0
    tool_failure: str = ""  # the unit server was unusable: the answer is never a label
    retryable: bool = False
    startup: bool = False  # a start-time rate limit: back off longer


def compose_prompt(prompt: str, schema: dict) -> str:
    return (
        f"{prompt.rstrip()}\n\n# Response format\n"
        "Reply with exactly one ```json fenced block matching this schema and nothing "
        f"after it.\n```\n{json.dumps(schema)}\n```\n"
    )


def cached_result(run_dir: Path) -> AgentJobResult | None:
    """A finished result.json is never rerun."""
    path = Path(run_dir) / "result.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("ok"):
            return AgentJobResult(**cached)
    return None


def sum_tokens(counts) -> dict[str, int]:
    """Token counts added up by kind (input, output, cache reads and writes, reasoning)."""
    out = dict.fromkeys(TOKEN_KEYS, 0)
    for c in counts:
        for k, v in (c or {}).items():
            out[k] = out.get(k, 0) + int(v or 0)
    return out


def read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def last_json_object(text: str) -> dict | None:
    for chunk in _FENCE.findall(text)[::-1]:
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    i = text.rfind("{")
    while i >= 0:
        try:
            obj, _ = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            return obj
        i = text.rfind("{", 0, i)
    return None


def retryable_text(*texts: str) -> bool:
    return any(k in t for t in texts for k in RETRYABLE)


def startup_text(*texts: str) -> bool:
    return any(k in t for t in texts for k in STARTUP)


def scratch_cwd(run_dir: Path) -> Path:
    """An empty directory outside any repository, one per job: the CLI runs from here."""
    base = Path(os.environ.get("DIRA_CACHE", Path.home() / ".cache" / "dira"))
    digest = hashlib.md5(str(run_dir).encode(), usedforsecurity=False).hexdigest()[:8]
    return base / "cwd" / f"{run_dir.name}-{digest}"


def scratch_home(run_dir: Path) -> Path:
    """A CLI configuration folder of the job's own, for a runner whose CLI would otherwise load
    the user's (their hooks, plugins and MCP servers). Removed with the scratch cwd."""
    cwd = scratch_cwd(run_dir)
    return cwd.parent.parent / "home" / cwd.name


def tool_lines(run_dir: Path) -> int:
    path = run_dir / "tools.jsonl"
    return len(path.read_text().splitlines()) if path.exists() else 0


def _run_once(
    cmd: list[str],
    run_dir: Path,
    timeout_s: float,
    suffix: str,
    *,
    cwd: Path,
    env: dict[str, str],
) -> tuple[int, str]:
    out = run_dir / f"cc{suffix}.jsonl"
    err = run_dir / f"cc{suffix}.err"
    with out.open("wb") as fo, err.open("wb") as fe:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=fo,
            stderr=fe,
            start_new_session=True,
            env=env,
        )
        LIVE.add(proc.pid)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return -9, "timeout"
        finally:
            LIVE.discard(proc.pid)
    if proc.pid in KILLED:
        KILLED.discard(proc.pid)
        return proc.returncode, "killed"
    return proc.returncode, err.read_text(errors="replace")


def kill_live(grace_s: float = 5.0) -> None:
    """Stop every running CLI: SIGTERM to its process group, then SIGKILL after `grace_s`."""
    for pgid in list(LIVE):
        KILLED.add(pgid)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            LIVE.discard(pgid)
    deadline = time.time() + grace_s
    while LIVE and time.time() < deadline:
        time.sleep(0.1)
    for pgid in list(LIVE):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        LIVE.discard(pgid)


def cli_attempt(
    job: Job, runner: Runner, model: str | None, effort: str, timeout_s: float, suffix: str
) -> tuple[int, str]:
    """One try as its own CLI process from an empty scratch cwd; the stream lands in
    cc{suffix}.jsonl. Returns the exit code and stderr ("killed" when `kill_live` stopped it)."""
    cwd = scratch_cwd(job.run_dir)
    cwd.mkdir(parents=True, exist_ok=True)
    cmd = runner.command(job, model, effort, cwd)
    env = {**os.environ, **runner.env(job)}
    try:
        return _run_once(cmd, job.run_dir, timeout_s, suffix, cwd=cwd, env=env)
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
        shutil.rmtree(scratch_home(job.run_dir), ignore_errors=True)


def run_job(
    job: Job,
    runner: Runner,
    *,
    model: str | None = None,
    effort: str = "high",
    timeout_s: float = 600,
    max_attempts: int = 2,
) -> AgentJobResult:
    """Run `job` as one CLI process per try (`cli_attempt`), with retries, the answer's schema
    check and the evidence rule."""
    model = model or runner.default_model
    job.run_dir = Path(job.run_dir).resolve()
    if job.image is not None:
        job.image = Path(job.image).resolve()
    cached = cached_result(job.run_dir)
    if cached is not None:
        return cached
    job.run_dir.mkdir(parents=True, exist_ok=True)
    (job.run_dir / "prompt.md").write_text(runner.prompt(job))
    runner.prepare(job)  # the CLI's config files
    t0 = time.time()
    res = AgentJobResult(
        ok=False, data=None, t_start=round(t0, 3), runner=runner.name, model=model or ""
    )
    limit = max_attempts
    attempt = 0
    while attempt < limit:
        attempt += 1
        res.attempts = attempt
        suffix = "" if attempt == 1 else f".attempt{attempt}"
        before = tool_lines(job.run_dir)
        code, stderr = cli_attempt(job, runner, model, effort, timeout_s, suffix)
        if stderr == "killed":
            res.note = "stopped"
            break
        events = read_jsonl(job.run_dir / f"cc{suffix}.jsonl")
        p = runner.parse(job, code, stderr, events, model)
        res.tokens = sum_tokens([res.tokens, p.tokens])
        res.premium_requests += p.premium_requests
        if p.cost_usd is not None:
            res.cost_usd = (res.cost_usd or 0.0) + p.cost_usd
        data = p.data if isinstance(p.data, dict) else None
        if data is None and p.text:
            data = last_json_object(p.text)
        failed = p.tool_failure
        if not failed and job.tools and tool_lines(job.run_dir) == before:
            failed = "no call reached the tool server"
        if failed:
            # The agent answered without ever seeing the site; never accept that as a label.
            # Startup contention causes this, so allow one more try than other failures get.
            res.note = f"tool server: {failed}"[:300]
            limit = max(limit, max_attempts + 1)
        elif data is not None:
            try:
                import jsonschema

                jsonschema.validate(data, job.schema)
                res.ok, res.data, res.note = True, data, ""
                break
            except jsonschema.ValidationError as exc:
                res.note = f"schema: {exc.message}"[:300]  # retried: small models slip
        else:
            res.note = f"exit {code}: {stderr.strip()[-300:] or 'no JSON in answer'}"
        if p.startup:
            limit = max(limit, STARTUP_ATTEMPTS)
        if attempt < limit:
            wait = BACKOFF_S * 2 ** (attempt - 1) + random.uniform(0, 1)  # nosec B311
            time.sleep(wait if p.startup else RETRY_SLEEP_S)
    res.t_end = round(time.time(), 3)
    res.wall_s = round(res.t_end - t0, 2)
    write_atomic(job.run_dir / "result.json", json.dumps(asdict(res), indent=1))
    return res
