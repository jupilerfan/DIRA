# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `dira` command: start the MCP server or run the same steps from the command line."""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path

import click

from dira import config


def _home(home: str | None) -> Path:
    from dira.mcp_server import home as default_home

    return Path(home).resolve() if home else default_home()


def _echo(obj) -> None:
    click.echo(json.dumps(obj, indent=1, default=str))


@click.group()
def main() -> None:
    pass


@main.command()
def serve() -> None:
    """Run the MCP server over standard input and output."""
    from dira.mcp_server import main as serve_main

    serve_main()


@main.command()
@click.argument("paths", nargs=-1, required=True)
def inspect(paths: tuple[str, ...]) -> None:
    """Show facts about imagery files, folders or patterns."""
    from dira import facts

    _echo(facts.inspect([Path(p).expanduser().resolve() for p in paths]))


@main.command()
@click.option("--imagery", "--image", multiple=True, help="A file, folder or pattern; repeatable.")
@click.option("--classes", help="Class names, separated by commas.")
@click.option("--description", help="Saved as [project] description.")
@click.option("--unit-m", type=float)
@click.option("--tile-m", type=float, help="Tile width in meters.")
@click.option("--labelers", type=int)
@click.option("--max-iters", type=int)
@click.option("--iters-per-epoch", type=int, help="Judge every N iterations; 0 never.")
@click.option("--colors", help="Hex colors, separated by commas.")
@click.option("--name")
@click.option("--runner", type=click.Choice(["copilot", "claude", "codex"]))
@click.option("--labeler-model")
@click.option("--judge-model")
@click.option("--effort")
@click.option("--budget-usd", type=float)
@click.option("--brief", type=click.Choice(config.BRIEFS))
@click.option("--brief-text", help="Brief text to save in dira/BRIEF.md.")
@click.option("--home")
def setup(
    home: str | None,
    imagery: tuple[str, ...],
    classes: str | None,
    description: str | None,
    iters_per_epoch: int | None,
    colors: str | None,
    brief: str | None,
    **kw,
) -> None:
    """Save the run settings. dira/pipeline.py is yours to write."""
    from dira import mcp_server

    h = _home(home)
    os.environ["DIRA_HOME"] = str(h)  # what `home()` reads
    extra = {
        "description": description.strip() if description else None,
        "iters_per_epoch": iters_per_epoch,
        "colors": [c.strip() for c in colors.split(",")] if colors else None,
        "brief": "provided" if brief == "provided" else None,  # dira/BRIEF.md is written
    }
    if brief == "provided" and not (kw.get("brief_text") or (h / config.BRIEF).exists()):
        raise click.ClickException("--brief provided needs --brief-text or dira/BRIEF.md")
    out = mcp_server.setup(  # its checks first: nothing is saved for a refused setup
        imagery=list(imagery) or None,
        classes=[c.strip() for c in classes.split(",") if c.strip()] if classes else None,
        brief="research" if brief == "research" else "infer" if brief == "infer" else None,
        **kw,
    )
    if any(v is not None for v in extra.values()):
        config.save(h, project=extra)
    _echo(out)


@main.command()
@click.option("--home")
def check(home: str | None) -> None:
    """Validate dira/pipeline.py and measure read, encoding, and training times."""
    from dira import check as _check

    out = _check.check(config.load(_home(home)))
    _echo(out)
    sys.exit(0 if out["ok"] else 1)


@main.command()
@click.option(
    "--project", "root", type=click.Path(file_okay=False), help="A run folder under dira/runs."
)
@click.option("--home")
@click.option("--iters", type=int)
@click.option("--detach", is_flag=True, help="Start in the background and return immediately.")
@click.option("--holds-lock", is_flag=True, hidden=True)  # a detached start handed over its lock
def run(
    root: str | None, home: str | None, iters: int | None, detach: bool, holds_lock: bool
) -> None:
    """Start or resume the mapping loop.

    Use --project without --detach to run a saved run folder in the foreground. Otherwise, run
    the configured project in the background. The detached process uses the foreground command.
    """
    from dira import runctl

    if detach or root is None:
        _echo(runctl.start(config.load(_home(home)), iters))
        return
    from dira import loop
    from dira.agents import runner
    from dira.core import write_atomic
    from dira.project import Project

    project = Project(Path(root))
    if not holds_lock:
        if not runctl.hold(project.root):
            raise click.ClickException(f"already running (pid {runctl.read_pid(project.root)})")
        write_atomic(project.root.parent / runctl.LAST, project.root.name)  # status follows it

    def on_term(signum, frame) -> None:
        runner.kill_live()
        project.progress(stopped=True, stage="stopped")
        os._exit(143)  # do not wait for the worker threads: their jobs are dead

    signal.signal(signal.SIGTERM, on_term)
    try:
        log = loop.run(project, int(iters or project.k["max_iters"]))
    except Exception as exc:
        project.progress(error=f"{type(exc).__name__}: {exc}", stage="error")
        raise
    _echo([{k: r[k] for k in ("iteration",)} | {"stop": r["sample"]["stop"]} for r in log])


@main.command()
@click.option("--home")
@click.option("--wait", is_flag=True)
@click.option("--timeout-s", type=float, default=110.0)
def status(home: str | None, wait: bool, timeout_s: float) -> None:
    """Show the state and latest iteration of the run started last."""
    from dira import runctl

    _echo(runctl.status(config.load(_home(home)), wait=wait, timeout_s=timeout_s))


@main.command()
@click.option("--home")
def stop(home: str | None) -> None:
    """Stop the background run. Use dira run to resume it."""
    from dira import runctl

    _echo(runctl.stop(config.load(_home(home))))


@main.command()
@click.option("--project", "root", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--iteration", "t", type=int)
@click.option("--out", type=click.Path(file_okay=False))
def export(root: str, t: int | None, out: str | None) -> None:
    """Write map.tif, labels.geojson, report.md, and diagnostics.html for an iteration (the latest
    by default)."""
    from dira import export as _export
    from dira.project import Project

    _echo(_export.export(Project(Path(root)), t, Path(out) if out else None))


if __name__ == "__main__":
    main()
