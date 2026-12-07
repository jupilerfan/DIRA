# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dira.core import write_atomic
from dira.proc import kill_tree, spawn

if TYPE_CHECKING:
    from dira.agents.runners import Runner

MCP_NAME = "unit"
TOKEN_KEYS = ("input", "output", "cache_read", "cache_write", "reasoning")
STARTUP = ("429", "too many requests", "Failed to load models")
STARTUP_ATTEMPTS = 5
BACKOFF_S = 3.0
RETRY_SLEEP_S = 2.0
LIVE: set[int] = set()
KILLED: set[int] = set()
SCRATCH: set[Path] = set()
STOPPING = threading.Event()
_SPAWN = threading.Lock()
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class McpSpec:
    url: str
    headers: tuple[tuple[str, str], ...] = ()


@dataclass
class Job:
    prompt: str
    run_dir: Path
    schema: dict
    mcp: McpSpec | None = None
    tools: tuple[str, ...] = ()
    image: Path | None = None
    web: bool = True


@dataclass
class AgentJobResult:
    ok: bool
    data: dict | None
    cost_usd: float | None = None
    premium_requests: int = 0
    tokens: dict = field(default_factory=lambda: dict.fromkeys(TOKEN_KEYS, 0))
    wall_s: float = 0.0
    attempts: int = 0
    note: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    runner: str = ""
    model: str = ""


@dataclass
class ParsedAttempt:
    text: str = ""
    data: dict | None = None
    tokens: dict = field(default_factory=lambda: dict.fromkeys(TOKEN_KEYS, 0))
    cost_usd: float | None = None
    premium_requests: int = 0
    tool_failure: str = ""
    startup: bool = False


def compose_prompt(prompt: str, schema: dict) -> str:
    return (
        f"{prompt.rstrip()}\n\n# Response format\n"
        "Reply with exactly one ```json fenced block matching this schema and nothing "
        f"after it.\n```\n{json.dumps(schema)}\n```\n"
    )


def cached_result(run_dir: Path) -> AgentJobResult | None:
    res = saved_result(run_dir)
    return res if res.ok else None


def saved_result(run_dir: Path) -> AgentJobResult:
    path = Path(run_dir) / "result.json"
    if not path.exists():
        return AgentJobResult(False, None, note="interrupted: no result.json")
    return AgentJobResult(**json.loads(path.read_text(encoding="utf-8")))


def sum_tokens(counts) -> dict[str, int]:
    out = dict.fromkeys(TOKEN_KEYS, 0)
    for c in counts:
        for k, v in (c or {}).items():
            out[k] = out.get(k, 0) + int(v or 0)
    return out


def read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    for line in path.read_text(errors="replace", encoding="utf-8").splitlines():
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


def startup_text(*texts: str) -> bool:
    return any(k in t for t in texts for k in STARTUP)


def scratch_cwd(run_dir: Path) -> Path:
    base = Path(os.environ.get("DIRA_CACHE", Path.home() / ".cache" / "dira"))
    digest = hashlib.md5(str(run_dir).encode(), usedforsecurity=False).hexdigest()[:8]
    return base / "cwd" / f"{run_dir.name}-{digest}"


def scratch_home(run_dir: Path) -> Path:
    cwd = scratch_cwd(run_dir)
    return cwd.parent.parent / "home" / cwd.name


def tool_lines(run_dir: Path) -> int:
    path = run_dir / "tools.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def _run_once(
    cmd: list[str],
    run_dir: Path,
    timeout_s: float,
    suffix: str,
    *,
    cwd: Path,
    env: dict[str, str],
    input: bytes | None = None,
) -> tuple[int, str, str]:
    out = run_dir / f"cc{suffix}.jsonl"
    err = run_dir / f"cc{suffix}.err"
    feeder, failed = None, [""]
    with out.open("wb") as fo, err.open("wb") as fe:
        stdin = subprocess.DEVNULL if input is None else subprocess.PIPE
        with _SPAWN:
            if STOPPING.is_set():
                return -15, "killed", ""
            proc = spawn(cmd, cwd=cwd, stdin=stdin, stdout=fo, stderr=fe, env=env)
            LIVE.add(proc.pid)
        try:
            if input is not None:  # a thread, so the timeout counts while the CLI reads
                feeder = _feed(proc.stdin, input, failed)
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)
            proc.wait()
            return -9, "timeout", ""
        finally:
            LIVE.discard(proc.pid)
    unsent = ""
    if feeder is not None:
        feeder.join(timeout=5)
        if feeder.is_alive():
            unsent = "stdin: the CLI exited before it read the whole prompt"
        elif failed[0]:
            unsent = f"stdin: {failed[0]}"
    if proc.pid in KILLED:
        KILLED.discard(proc.pid)
        return proc.returncode, "killed", ""
    return proc.returncode, err.read_text(errors="replace", encoding="utf-8"), unsent


def _feed(pipe, data: bytes, failed: list[str]) -> threading.Thread:
    def run() -> None:
        try:
            pipe.write(data)
            pipe.close()
        except OSError as exc:
            failed[0] = f"{type(exc).__name__}: {exc}"
            with contextlib.suppress(OSError):
                pipe.close()

    feeder = threading.Thread(target=run, daemon=True)
    feeder.start()
    return feeder


def kill_live(grace_s: float = 5.0) -> None:
    with _SPAWN:
        STOPPING.set()
    for pgid in list(LIVE):
        KILLED.add(pgid)
        kill_tree(pgid, force=False)
    deadline = time.time() + grace_s
    while LIVE and time.time() < deadline:
        time.sleep(0.1)
    for pgid in list(LIVE):
        kill_tree(pgid)
        LIVE.discard(pgid)
    for run_dir in list(SCRATCH):
        shutil.rmtree(scratch_cwd(run_dir), ignore_errors=True)
        shutil.rmtree(scratch_home(run_dir), ignore_errors=True)


def cli_attempt(
    job: Job, runner: Runner, model: str | None, effort: str, timeout_s: float, suffix: str
) -> tuple[int, str, str]:
    cwd = scratch_cwd(job.run_dir)
    cwd.mkdir(parents=True, exist_ok=True)
    SCRATCH.add(job.run_dir)
    cmd = runner.command(job, model, effort, cwd)
    env = {**os.environ, **runner.env(job)}
    try:
        return _run_once(
            cmd, job.run_dir, timeout_s, suffix, cwd=cwd, env=env, input=runner.stdin(job)
        )
    finally:
        SCRATCH.discard(job.run_dir)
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
    model = model or runner.default_model
    job.run_dir = Path(job.run_dir).resolve()
    if job.image is not None:
        job.image = Path(job.image).resolve()
    cached = cached_result(job.run_dir)
    if cached is not None:
        return cached
    job.run_dir.mkdir(parents=True, exist_ok=True)
    (job.run_dir / "prompt.md").write_text(runner.prompt(job), encoding="utf-8")
    runner.prepare(job)
    t0 = time.time()
    res = AgentJobResult(
        ok=False, data=None, t_start=round(t0, 3), runner=runner.name, model=model or ""
    )
    limit = 1 if job.tools else max_attempts
    attempt = 0
    while attempt < limit:
        attempt += 1
        res.attempts = attempt
        suffix = "" if attempt == 1 else f".attempt{attempt}"
        before = tool_lines(job.run_dir)
        code, stderr, unsent = cli_attempt(job, runner, model, effort, timeout_s, suffix)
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
        if data is None and code == 0 and job.tools and not job.schema.get("required"):
            data = {}
        failed = p.tool_failure
        if not failed and job.tools and tool_lines(job.run_dir) == before:
            failed = "no call reached the tool server"
        if failed:
            res.note = f"tool server: {failed}"[:300]
            if not job.tools:
                limit = max(limit, max_attempts + 1)
        elif unsent and code == 0:  # an answer to part of the prompt is never accepted
            res.note = unsent[:300]
        elif data is not None and not unsent and (code == 0 or not job.tools):
            try:
                import jsonschema

                jsonschema.validate(data, job.schema)
                res.ok, res.data, res.note = True, data, ""
                break
            except jsonschema.ValidationError as exc:
                res.note = f"schema: {exc.message}"[:300]
        else:
            res.note = f"exit {code}: {stderr.strip()[-300:] or 'no JSON in answer'}"
        if p.startup and not (job.tools and tool_lines(job.run_dir) > before):
            limit = max(limit, STARTUP_ATTEMPTS)
        elif job.tools:
            break
        if attempt < limit:
            wait = BACKOFF_S * 2 ** (attempt - 1) + random.uniform(0, 1)  # nosec B311
            time.sleep(wait if p.startup else RETRY_SLEEP_S)
    res.t_end = round(time.time(), 3)
    res.wall_s = round(res.t_end - t0, 2)
    write_atomic(job.run_dir / "result.json", json.dumps(asdict(res), indent=1))
    return res
