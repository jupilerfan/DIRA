# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""One labeler job's tools: `read` over the pipeline's datasets plus the spatial memory tools,
served over HTTP by `dira.agents.unit_http`.

Every `read` names its place; the job's `read.Places` allow list takes the site of the task the
harness claimed for the job at its start, or of a region task when `pin` pins it at x and y of a
view.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import memory, read, spatial
from dira.agents.runner import MCP_NAME


def logged(fn, log_path: Path | None):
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
                rec = {"t": round(t0, 3), "tool": fn.__name__, "args": kwargs, "ok": ok}
                rec |= {"n_images": n_img, "dur_ms": math.ceil((time.time() - t0) * 1000)}
                with log_path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")

    return wrapper


def job_tools(run, run_dir: Path | None) -> dict:
    """One job's tools, each logging to `run_dir`/tools.jsonl: `read` over the pipeline's datasets
    (its allow list holding the site of the job's task, or later of its pin) and the memory
    tools. This is the one place that decides them: the run's `Run.labeler_tools`, without
    `pin` when the job's task has a place. `run` is shared: the pipeline and its GDAL handles
    load once per process."""
    pipeline = run.pipeline
    log = run_dir / "tools.jsonl" if run_dir else None
    job = run_dir.name if run_dir else "tool"
    mem = run.memory()
    ex = spatial.Explorer(run, pipeline, mem, job)
    fns: dict = read.tools(pipeline.datasets, pipeline.unit_m, None, ex)
    places = fns["read"].places
    bind = places.site
    fns |= memory.tools(
        mem,
        job,
        bind,
        ds=pipeline.dataset,
        unit_m=pipeline.unit_m,
        classes=pipeline.classes,
        labels=lambda: spatial.label_arrays(run),
        earlier=lambda lon, lat: spatial.earlier_labels(run, lon, lat),
        iteration=run.iteration,
        locate=ex.locate,
    )
    held = mem.held(job)  # the task the harness claimed for this job
    if held is not None and held.at is not None:
        bind(*held.at)
        del fns["pin"]
    return {name: logged(fns[name], log) for name in run.labeler_tools if name in fns}


def make_server(case_name: str, fns: dict) -> MCPServer:
    """The unit server over `fns`, each tool described by its docstring."""
    server = MCPServer(
        MCP_NAME,
        instructions=f"Imagery and the spatial memory for {case_name}.",
        log_level="WARNING",
    )
    for name, fn in fns.items():
        doc = inspect.cleandoc(fn.__doc__ or "")
        server.add_tool(fn, name=name, description=doc, structured_output=False)
    return server
