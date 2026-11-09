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


def _names(text: str | None) -> list[str] | None:
    return None if text is None else [c.strip() for c in text.split(",") if c.strip()]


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
@click.option("--labelers", type=int)
@click.option("--max-iters", type=int)
@click.option("--colors", help="Hex colors, separated by commas.")
@click.option("--name")
@click.option("--runner", type=click.Choice(["copilot", "claude", "codex"]))
@click.option("--labeler-model")
@click.option("--effort")
@click.option("--brief-text", help="Brief text to save in dira/BRIEF.md.")
@click.option(
    "--labeler-capabilities",
    help='web, memory or notes, separated by commas; "" for none of them.',
)
@click.option("--sampler-capabilities", help='web, or "" for none: what sampler agent jobs may do.')
@click.option("--home")
def setup(
    home: str | None,
    imagery: tuple[str, ...],
    classes: str | None,
    description: str | None,
    colors: str | None,
    labeler_capabilities: str | None,
    sampler_capabilities: str | None,
    **kw,
) -> None:
    """Save the run settings. dira/pipeline.py is yours to write."""
    from dira import mcp_server

    h = _home(home)
    os.environ["DIRA_HOME"] = str(h)  # what `home()` reads
    extra = {
        "description": description.strip() if description else None,
        "colors": [c.strip() for c in colors.split(",")] if colors else None,
    }
    out = mcp_server.setup(  # its checks first: nothing is saved for a refused setup
        imagery=list(imagery) or None,
        classes=[c.strip() for c in classes.split(",") if c.strip()] if classes else None,
        labeler_capabilities=_names(labeler_capabilities),
        sampler_capabilities=_names(sampler_capabilities),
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
        log = loop.run(project, int(iters or project.settings["max_iters"]))
    except Exception as exc:
        project.progress(error=f"{type(exc).__name__}: {exc}", stage="error")
        raise
    _echo([{k: r[k] for k in ("iteration",)} | {"stop": r["stop"]["stop"]} for r in log])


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
@click.option("--full", is_flag=True, help="Map every window of the layout with the model.")
def export(root: str, t: int | None, out: str | None, full: bool) -> None:
    """Write map.tif, labels.geojson, report.md, and diagnostics.html for an iteration (the latest
    by default). With --full, map.tif covers every window of the encoder's layout, not only the
    windows the iteration mapped."""
    from dira import export as _export
    from dira.project import Project

    _echo(_export.export(Project(Path(root)), t, Path(out) if out else None, full))


if __name__ == "__main__":
    main()
