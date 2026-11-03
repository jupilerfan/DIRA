# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The run's tool server over HTTP: one MCP endpoint inside the worker process, shared by every
labeler job of the run, so a job starts without booting a Python process of its own.

A session names its job with the `X-Dira-Session` header on every request; the tools dispatch
to that job's closures (`unit_server.job_tools`), created by `bind` when the job starts and
dropped by `unbind` when it ends. One template job provides tool schemas and descriptions;
each session lists only the tools its job has."""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from dira.agents.unit_server import job_tools, make_server
from dira.project import Project

HEADER = "X-Dira-Session"
_SERVERS: dict[str, UnitHttpServer] = {}
_LOCK = threading.Lock()


def server_for(project: Project) -> UnitHttpServer:
    """The run's HTTP tool server, started on first use and shared by every job of the run."""
    key = str(project.root.resolve())
    with _LOCK:
        srv = _SERVERS.get(key)
        if srv is None or not srv.alive():
            srv = _SERVERS[key] = UnitHttpServer(project).start()
        return srv


def stop_all() -> None:
    for srv in list(_SERVERS.values()):
        srv.stop()


class UnitHttpServer:
    def __init__(self, project: Project):
        self.project = project
        self.jobs: dict[str, dict] = {}
        self.port: int | None = None
        self._lock = threading.Lock()
        self._server = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def bind(self, token: str, run_dir: Path) -> dict:
        Path(run_dir).mkdir(parents=True, exist_ok=True)  # the tool log lives there
        fns = job_tools(self.project, Path(run_dir))
        with self._lock:
            self.jobs[token] = fns
        return fns

    def unbind(self, token: str) -> None:
        with self._lock:
            self.jobs.pop(token, None)

    @contextmanager
    def bound(self, token: str, run_dir: Path):
        """Bind `token` to the job for the body's duration, unbind after."""
        fns = self.bind(token, run_dir)
        try:
            yield fns
        finally:
            self.unbind(token)

    def _dispatcher(self, name: str, template):
        def tool(ctx: Context, **kwargs):
            fns = self._tools_for(ctx.headers)
            if name not in fns:
                raise ToolError(f"this job has no {name} tool")
            return fns[name](**kwargs)

        sig = inspect.signature(template)
        ctx = inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context)
        tool.__signature__ = sig.replace(parameters=[*sig.parameters.values(), ctx])  # type: ignore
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

    async def _list_job_tools(
        self, ctx: ServerRequestContext, call_next: CallNext
    ) -> HandlerResult:
        if ctx.method != "tools/list":
            return await call_next(ctx)
        fns = self._tools_for(ctx.request.headers if ctx.request is not None else None)
        result = await call_next(ctx)
        if not isinstance(result, dict):
            raise TypeError("tools/list returned no tool list")
        return result | {"tools": [t for t in result["tools"] if t["name"] in fns]}

    def start(self) -> UnitHttpServer:
        import uvicorn

        template = job_tools(self.project, None)
        fns = {name: self._dispatcher(name, template[name]) for name in template}
        server = make_server(self.project.pipeline.name, fns)
        server.middleware.append(self._list_job_tools)
        app = server.streamable_http_app(stateless_http=True, json_response=True)
        config = uvicorn.Config(  # port 0: the OS picks a free one, no probe-then-bind race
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
            _SERVERS.pop(str(self.project.root.resolve()), None)
