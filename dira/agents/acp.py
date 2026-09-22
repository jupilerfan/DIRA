# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""GitHub Copilot over the Agent Client Protocol (`copilot --acp`): one CLI process per run and
one session per job, instead of one process per job.

A `-p` job pays the CLI's boot and its teardown, about eight seconds around a ten-second
conversation. Here the process boots once; `Pool` keeps `spare` sessions created ahead of need
and `attempt` runs a job's prompt in one of them: the prompt as text plus the job's image as an
image block, the run's unit server attached over HTTP with a per-session token, every
`session/update` notification appended to the job's cc.jsonl, then the answer and usage in a
final `result` line. The session is closed afterwards. `runner.run_job` drives the retries and
reads the answer back through the Copilot runner's `parse`, as for a `-p` job."""

from __future__ import annotations

import atexit
import base64
import itertools
import json
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from dira.agents import runner as _runner
from dira.agents import unit_http
from dira.agents.runner import Job
from dira.agents.runners.base import effort_level
from dira.agents.unit_http import HEADER

if TYPE_CHECKING:
    from dira.agents.runners.base import Runner
    from dira.project import Project

PROTOCOL_VERSION = 1
NEW_SESSION_S = 120.0
_POOLS: dict[str, Pool] = {}
_LOCK = threading.Lock()


class AcpError(Exception):
    pass


class Process:
    """One `copilot --acp` process: JSON-RPC over its stdio, requests answered by id, session
    notifications routed to the sink registered for their session, the agent's permission
    requests granted."""

    def __init__(self, cmd: list[str], cwd: Path, env: dict[str, str], err: Path):
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err.open("ab"),
            env=env,
            start_new_session=True,
            text=True,
            encoding="utf-8",  # Copilot writes UTF-8 whatever the locale says
            errors="replace",
            bufsize=1,
        )
        _runner.LIVE.add(self.proc.pid)
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._waiters: dict[int, tuple[threading.Event, list]] = {}
        self.sinks: dict[str, Callable[[dict], None]] = {}
        self.dead = threading.Event()
        self.dropped = 0  # lines the reader could not deliver
        threading.Thread(target=self._read, daemon=True, name="acp-reader").start()

    @property
    def pid(self) -> int:
        return self.proc.pid

    def _send(self, obj: dict) -> None:
        line = json.dumps(obj) + "\n"
        with self._lock:
            if self.dead.is_set() or self.proc.stdin is None:
                raise AcpError("copilot exited")
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise AcpError(f"copilot pipe closed: {exc}") from exc

    def request(self, method: str, params: dict, timeout: float) -> dict:
        i = next(self._ids)
        ev: threading.Event = threading.Event()
        box: list = []
        self._waiters[i] = (ev, box)
        self._send({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
        if not ev.wait(timeout):
            self._waiters.pop(i, None)
            raise TimeoutError(method)
        m = box[0]
        if "error" in m:
            raise AcpError(json.dumps(m["error"]))
        return m.get("result") or {}

    def post(self, method: str, params: dict) -> None:
        """A request whose reply nobody waits for (`_read` drops it)."""
        self._send({"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": params})

    def notify(self, method: str, params: dict) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _read(self) -> None:
        """The reader thread: every line routed until the pipe closes. One bad line, sink or
        reply must not stop it, since every waiter of every session depends on it."""
        try:
            for line in self.proc.stdout or ():
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(m, dict):
                    try:
                        self._dispatch(m)
                    except Exception:
                        self.dropped += 1  # a sink whose job finished, a pipe closed under us
        finally:
            self.dead.set()
            for ev, box in list(self._waiters.values()):
                box.append({"error": {"code": -1, "message": "copilot exited"}})
                ev.set()
            self._waiters.clear()
            _runner.LIVE.discard(self.proc.pid)

    def _dispatch(self, m: dict) -> None:
        if "method" in m and "id" in m:
            self._answer(m)
        elif "method" in m:
            sid = (m.get("params") or {}).get("sessionId")
            sink = self.sinks.get(str(sid))
            if sink is not None:
                sink(m)
        elif "id" in m:
            w = self._waiters.pop(m["id"], None)
            if w is not None:
                w[1].append(m)
                w[0].set()

    def _answer(self, m: dict) -> None:
        if m["method"] == "session/request_permission":
            opts = (m.get("params") or {}).get("options") or []
            pick = next((o for o in opts if str(o.get("kind", "")).startswith("allow")), None)
            pick = pick or (opts[0] if opts else None)
            if pick is None:
                result: dict = {"outcome": {"outcome": "cancelled"}}
            else:
                result = {"outcome": {"outcome": "selected", "optionId": pick["optionId"]}}
            self._send({"jsonrpc": "2.0", "id": m["id"], "result": result})
        else:
            err = {"code": -32601, "message": f"unsupported: {m['method']}"}
            self._send({"jsonrpc": "2.0", "id": m["id"], "error": err})

    def close(self, grace_s: float = 5.0) -> None:
        if self.proc.poll() is not None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        _runner.LIVE.discard(self.proc.pid)


class Session:
    def __init__(self, id: str, token: str | None):
        self.id = id
        self.token = token  # names the job to the unit server; None for a bare session


class Pool:
    """The run's Copilot process, its unit server and its warm sessions. `attempt` is one job's
    try: it takes a session (created earlier when one is spare, on the spot otherwise), binds the
    unit server to the job, runs the prompt and closes the session; a replacement is created in
    the background so the next job finds one ready. Only labeler sessions, the run's model and
    effort with the unit server attached, are kept warm."""

    def __init__(self, project: Project, runner: Runner):
        k = project.k
        self.project, self.runner = project, runner
        self.tools = project.labeler_tools()
        self.spare = int(k["workers"]) if self.tools else 0  # bare sessions are made on the spot
        self.model: str | None = k["model"]
        self.effort = str(k["effort"])
        self.http = unit_http.server_for(project)
        self._proc: Process | None = None
        self._ready: list[Session] = []
        self._creating = 0
        self._cv = threading.Condition()
        self._closed = False  # `close` ran: no session, no process is started after it
        self._killed = False  # `kill_live` stopped the process: same, and jobs report it
        self.root = project.root / "acp"
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- process
    def process(self) -> Process:
        with self._cv:
            if self.killed():
                raise AcpError("stopped")
            if self._closed:
                raise AcpError("closed")
            if self._proc is None or self._proc.dead.is_set():
                self._proc = self._spawn()  # known to `killed` from here, initialized or not
                self._ready.clear()  # sessions of a dead process are gone with it
                self._initialize(self._proc)
            return self._proc

    def killed(self) -> bool:
        """Whether `kill_live` stopped the run's process. Observed once from `KILLED` and then
        remembered here, so the pid leaves the set (a later process may get it back) and the
        pool never restarts."""
        if not self._killed and self._proc is not None and self._proc.pid in _runner.KILLED:
            self._killed = True
            _runner.KILLED.discard(self._proc.pid)
        return self._killed

    def _spawn(self) -> Process:
        cwd = _runner.scratch_cwd(self.root)
        cwd.mkdir(parents=True, exist_ok=True)
        cmd = self.runner.acp_command(self.root, self.model, self.effort, self.tools)
        env = {**os.environ, **self.runner.env(Job("", self.root, {}))}
        return Process(cmd, cwd, env, self.root / "acp.err")

    @staticmethod
    def _initialize(proc: Process) -> None:
        caps = {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}
        params = {"protocolVersion": PROTOCOL_VERSION, "clientCapabilities": caps}
        proc.request("initialize", params, NEW_SESSION_S)

    # ---- sessions
    def _create(self, model: str | None, effort: str, tools: bool) -> Session:
        proc = self.process()
        token = uuid.uuid4().hex if tools else None
        servers: list[dict] = []
        if token is not None:
            headers = [{"name": HEADER, "value": token}]
            server = {"type": "http", "name": _runner.MCP_NAME, "url": self.http.url}
            servers = [server | {"headers": headers}]
        cwd = _runner.scratch_cwd(self.root)
        params = {"cwd": str(cwd), "mcpServers": servers}
        sid = str(proc.request("session/new", params, NEW_SESSION_S)["sessionId"])
        for key, value in (("model", model), ("reasoning_effort", effort_level(effort))):
            if value:
                params = {"sessionId": sid, "configId": key, "value": value}
                proc.request("session/set_config_option", params, NEW_SESSION_S)
        return Session(sid, token)

    def _refill(self) -> None:
        with self._cv:
            if self._closed or self.spare - len(self._ready) - self._creating <= 0:
                return
            self._creating += 1
        try:
            s = self._create(self.model, self.effort, True)
        except Exception:
            s = None
        with self._cv:
            self._creating -= 1
            if s is not None:
                self._ready.append(s)
            self._cv.notify_all()

    def warm(self, n: int | None = None) -> None:
        """Start creating sessions in the background until `n` (default `spare`) are ready or
        under way."""
        with self._cv:
            if self._closed:
                return
            want = (self.spare if n is None else n) - len(self._ready) - self._creating
        for _ in range(max(want, 0)):
            threading.Thread(target=self._refill, daemon=True, name="acp-warm").start()

    def take(self, model: str | None, effort: str, tools: bool) -> Session:
        """A warm session when the job wants what the pool keeps warm, else a fresh one (the
        judge's bare session is made on the spot); the spares are topped up either way."""
        s = None
        if (model, effort, tools) == (self.model, self.effort, True):
            with self._cv:
                # the first iteration arrives while `warm` is still creating: wait for that work
                # instead of starting a second round of session/new
                self._cv.wait_for(
                    lambda: bool(self._ready) or not self._creating, timeout=NEW_SESSION_S
                )
                if self._ready:
                    s = self._ready.pop()
        if s is None:
            s = self._create(model, effort, tools)
        self.warm()
        return s

    # ---- one job attempt
    def attempt(
        self,
        job: Job,
        runner: Runner,
        model: str | None,
        effort: str,
        timeout_s: float,
        suffix: str,
    ) -> tuple[int, str]:
        """Run `job` once; writes cc{suffix}.jsonl and returns (exit code, stderr) like a CLI
        run: 0 with the answer in the stream, -9 on timeout, 1 with the error otherwise."""
        out = job.run_dir / f"cc{suffix}.jsonl"
        t0 = time.time()
        lock = threading.Lock()

        def result_line(f, code: int, err: str, result: dict | None, stage: str) -> None:
            """`stage`: "session" when no prompt was sent (the process or session/new failed,
            what a start-time rate limit looks like), "prompt" once one was."""
            rec: dict = {"type": "result", "exitCode": code, "t0": round(t0, 3), "stage": stage}
            rec |= {"t1": round(time.time(), 3), "acp": result, "error": err or None}
            f.write(json.dumps(rec) + "\n")

        try:
            s = self.take(model, effort, bool(job.tools))
            proc = self.process()
        except (AcpError, TimeoutError) as exc:
            with out.open("w") as f:  # no session: a result line the parser still reads
                result_line(f, 1, str(exc), None, "session")
            return 1, "killed" if self.killed() else f"acp session: {exc}"
        bound = self.http.bound(s.token, job.run_dir) if s.token is not None else nullcontext()
        code, err = 0, ""
        result: dict | None = None
        with bound, out.open("w") as f:

            def sink(m: dict) -> None:
                with lock:
                    if not f.closed:
                        f.write(json.dumps({"t": round(time.time(), 3)} | m) + "\n")
                        f.flush()

            proc.sinks[s.id] = sink
            try:
                blocks: list[dict] = [{"type": "text", "text": runner.prompt(job)}]
                if job.image is not None:
                    data = base64.b64encode(Path(job.image).read_bytes()).decode()
                    blocks.append({"type": "image", "data": data, "mimeType": "image/png"})
                params = {"sessionId": s.id, "prompt": blocks}
                result = proc.request("session/prompt", params, timeout_s)
            except TimeoutError:
                code, err = -9, "timeout"
                try:
                    proc.notify("session/cancel", {"sessionId": s.id})
                except AcpError:
                    pass
            except (AcpError, OSError) as exc:
                code, err = 1, str(exc)
            finally:
                proc.sinks.pop(s.id, None)
                with lock:
                    result_line(f, code, err, result, "prompt")
                if not proc.dead.is_set():
                    try:
                        proc.post("session/close", {"sessionId": s.id})
                    except AcpError:
                        pass
        return code, "killed" if self.killed() else err

    def recycle(self) -> None:
        """Drop the run's Copilot process at the end of an iteration. The CLI keeps every session
        it has served in memory, so one process that serves a whole run grows by gigabytes per
        iteration; one process per iteration stays small. The spare sessions go with it; the next
        iteration's first job starts a fresh process and `take` refills the spares."""
        with self._cv:
            if self._closed or self.killed():
                return
            proc, self._proc = self._proc, None
            self._ready.clear()
        if proc is not None:
            proc.close()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            proc, self._proc = self._proc, None
            self._ready.clear()
        if proc is not None:
            proc.close()  # the HTTP unit server is run-level (unit_http.stop_all), not the pool's
        with _LOCK:
            _POOLS.pop(str(self.project.root.resolve()), None)


def pool_for(project: Project, runner: Runner) -> Pool:
    key = str(project.root.resolve())
    with _LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = _POOLS[key] = Pool(project, runner)
        return pool


def pool_of(project: Project) -> Pool | None:
    """The run's pool if a job or `warm` created one."""
    return _POOLS.get(str(project.root.resolve()))


def close_all() -> None:
    for pool in list(_POOLS.values()):
        pool.close()


atexit.register(close_all)
