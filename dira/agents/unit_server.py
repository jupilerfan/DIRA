# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import functools
import inspect
import json
import math
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, get_type_hints

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import labels, read
from dira.agents.runner import MCP_NAME
from dira.core import read_json
from dira.job import Job
from dira.samplers import Pick

if TYPE_CHECKING:
    from dira.run import Run

HEADER = "X-Dira-Session"
_SERVERS: dict[str, UnitHttpServer] = {}
_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()  # appends from concurrent calls can overwrite each other on Windows


def logged(fn, log_path: Path | None, name: str):
    @functools.wraps(fn)
    def wrapper(**kwargs):
        t0 = time.time()
        ok, n_img = False, 0
        try:
            out = fn(**kwargs)
            ok = True
            if isinstance(out, list):
                n_img = sum(1 for x in out if not isinstance(x, str))
            return out
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            if log_path is not None:
                rec = {"t": round(t0, 3), "tool": name, "args": kwargs, "ok": ok}
                rec |= {"n_images": n_img, "dur_ms": math.ceil((time.time() - t0) * 1000)}
                with _LOG_LOCK, log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")

    return wrapper


PICK = "pick.json"


def job_tools(run, run_dir: Path) -> dict:
    pipeline = run.pipeline
    pick = Pick(**read_json(run_dir / PICK)) if (run_dir / PICK).exists() else None
    own = run_dir / labels.FILE
    committed = labels.load(run.root / labels.FILE)
    job = Job(
        pipeline,
        pick,
        name=run_dir.name,
        iteration=run.iteration,
        committed=committed,
        own=own,
        images_left=run.settings["image_budget"],
    )
    fns = {
        "read": read.tool(job, pipeline.datasets),
        "draw": labels.draw_tool(job),
    }
    return {name: logged(fn, run_dir / "tools.jsonl", name) for name, fn in fns.items()}


def make_server(case_name: str, fns: dict) -> MCPServer:
    server = MCPServer(
        MCP_NAME,
        instructions=f"Imagery and the labels for {case_name}.",
        log_level="WARNING",
    )
    for name, fn in fns.items():
        doc = inspect.cleandoc(fn.__doc__ or "")
        server.add_tool(fn, name=name, description=doc, structured_output=False)
    return server


def server_for(run: Run) -> UnitHttpServer:
    key = str(run.root.resolve())
    with _LOCK:
        srv = _SERVERS.get(key)
        if srv is None or not srv.alive():
            srv = _SERVERS[key] = UnitHttpServer(run).start()
        return srv


def stop_all() -> None:
    for srv in list(_SERVERS.values()):
        srv.stop()


def parameter_hints(fn) -> dict:
    fn = inspect.unwrap(fn)

    def params(): ...

    ann = getattr(fn, "__annotations__", None) or {}
    params.__annotations__ = {k: v for k, v in ann.items() if k != "return"}
    return get_type_hints(params, getattr(fn, "__globals__", {}), include_extras=True)


class UnitHttpServer:
    def __init__(self, run: Run):
        self.run = run
        self.jobs: dict[str, dict] = {}
        self.port: int | None = None
        self._lock = threading.Lock()
        self._server = None
        self._thread: threading.Thread | None = None
        self.names: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def bind(self, token: str, run_dir: Path) -> dict:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        fns = job_tools(self.run, Path(run_dir))
        with self._lock:
            self.jobs[token] = fns
        return fns

    @contextmanager
    def bound(self, token: str, run_dir: Path):
        fns = self.bind(token, run_dir)
        try:
            yield fns
        finally:
            with self._lock:
                self.jobs.pop(token, None)

    def _dispatcher(self, name: str, template):
        def tool(ctx: Context, **kwargs):
            fns = self._tools_for(ctx.headers)
            if name not in fns:
                raise ToolError(f"this job has no {name} tool")
            return fns[name](**kwargs)

        sig = inspect.signature(template)
        hints = parameter_hints(template)
        params = [
            p.replace(annotation=hints.get(p.name, p.annotation)) for p in sig.parameters.values()
        ]
        ctx = inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context)
        tool.__signature__ = sig.replace(parameters=[*params, ctx])  # type: ignore
        tool.__doc__ = template.__doc__
        return tool

    def _tools_for(self, headers: Mapping[str, str] | None) -> dict:
        headers = headers or {}
        token = headers.get(HEADER.lower()) or headers.get(HEADER)
        with self._lock:
            fns = self.jobs.get(str(token))
        if fns is None:
            raise ToolError("this session is bound to no job")
        return fns

    def start(self) -> UnitHttpServer:
        import uvicorn

        template = job_tools(self.run, self.run.root / "tool-template")
        self.names = tuple(template)
        fns = {name: self._dispatcher(name, template[name]) for name in template}
        server = make_server(self.run.pipeline.name, fns)
        app = server.streamable_http_app(stateless_http=True, json_response=True)
        config = uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning", access_log=False
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True, name="unit-http")
        self._thread.start()
        deadline = time.time() + 30
        while not self._server.started:
            if time.time() > deadline or not self._thread.is_alive():
                raise RuntimeError("unit HTTP server did not start")
            time.sleep(0.02)
        self.port = self._server.servers[0].sockets[0].getsockname()[1]
        return self

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)
        with _LOCK:
            _SERVERS.pop(str(self.run.root.resolve()), None)
