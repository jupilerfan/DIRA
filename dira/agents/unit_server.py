# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Per-job MCP server: `read` over the pipeline's datasets plus the spatial memory tools.

Bound by `--project` (the run dir under dira/runs), `--run-dir` (tool log; its name is the job's
id in the memory) and optionally `--unit`, the job's site from the start (tests, tools). Every
`read` names its place; the job's `read.Places` allow list takes the site when the job claims a
task, when `claim_task` pins an explore task at x and y of a view, when `review_mistake` moves a
defender to a new site, or at start when an earlier attempt of the same job already holds one,
and a practice place while `practice` holds one open. The judge has no tools and runs without
this server.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import math
import sys
import time
import zlib
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import memory, practice, read, spatial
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


def job_tools(project, unit: int | None, run_dir: Path | None) -> dict:
    """One job's tools, each logging to `run_dir`/tools.jsonl: `read` over the pipeline's datasets
    (its allow list holding `unit`, the task the job already holds, or later a claim's), the
    memory tools, the explorer's and the practice tools, pruned as the run's `[ablation]` says
    (`Project.labeler_tools`). `project` is shared: the pipeline and its GDAL handles load once
    per process."""
    pipeline, a = project.pipeline, project.ablation
    log = run_dir / "tools.jsonl" if run_dir else None
    job = run_dir.name if run_dir else "tool"
    mem = project.memory()
    ex = spatial.Explorer(project, pipeline, mem, job)
    explore = project.judged  # only a judge posts explore tasks
    coach = pipeline.practice if "practice" in project.labeler_tools() else None
    fns: dict = read.tools(
        pipeline.datasets,
        unit,
        ex if explore else None,
        zoom=a["zoom"],
        bands=a["bands"],
        timeseries=a["timeseries"],
        at=a["at"],
        patch_units=a["patch_units"],
        practice=coach.imagery if coach is not None else None,
    )
    places = fns["read"].places
    bind = places.site
    held = mem.held(job)  # a claim left by the harness or an earlier attempt of this job
    if unit is None and held is not None and held.unit is not None:
        bind(int(held.unit))
    fns |= memory.tools(
        mem,
        job,
        bind,
        ds=pipeline.dataset,
        classes=pipeline.classes,
        labels=lambda: spatial.label_arrays(project),
        iteration=project.iteration,
        locate=ex.locate,
    )
    fns |= ex.tools(bind)
    if coach is not None:
        rng = project.rng(salt=zlib.crc32(job.encode()))
        fns |= practice.tools(coach, pipeline, places, run_dir, rng)
    return {name: logged(fns[name], log) for name in project.labeler_tools()}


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


def build_server(project_dir: Path, unit: int | None, run_dir: Path | None) -> MCPServer:
    from dira.project import Project

    project = Project(project_dir)
    return make_server(project.pipeline.name, job_tools(project, unit, run_dir))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--unit", type=int)
    a = ap.parse_args(argv)
    project_dir = Path(a.project)
    unit = a.unit
    run_dir = Path(a.run_dir) if a.run_dir else None
    print(f"[{MCP_NAME}] stdio server for {run_dir.name if run_dir else 'a tool'}", file=sys.stderr)
    build_server(project_dir, unit, run_dir).run(transport="stdio")


if __name__ == "__main__":
    main()
