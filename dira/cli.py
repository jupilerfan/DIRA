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
@click.argument("image", type=click.Path(exists=True, dir_okay=False))
@click.option("--unit-m", type=float, default=None, help="Unit width in meters; default one pixel.")
@click.option("--cell-m", type=float, default=None, help="Cell width in meters; default automatic.")
def inspect(image: str, unit_m: float | None, cell_m: float | None) -> None:
    """Show image details and suggest a mapping grid."""
    from dira import raster

    _echo(raster.inspect(Path(image), unit_m, cell_m))


@main.command()
@click.option("--image", required=True)
@click.option("--classes", required=True, help="Class names, separated by commas.")
@click.option("--description")
@click.option("--unit-m", type=float)
@click.option("--cell-m", type=float, help="Cell width in meters; default automatic.")
@click.option("--dataset", help="Built-in source: sentinel2, sentinel1, landsat8, landsat9, ...")
@click.option("--labelers", type=int)
@click.option("--max-iters", type=int)
@click.option("--iters-per-epoch", type=int, help="Judge every N iterations; 0 never.")
@click.option("--colors", help="Hex colors, separated by commas.")
@click.option("--name")
@click.option("--encoder", type=click.Choice(["pixels", "dinov2"]))
@click.option("--trainer", type=click.Choice(["rf"]))
@click.option("--runner", type=click.Choice(["copilot", "claude", "codex"]))
@click.option("--labeler-model")
@click.option("--judge-model")
@click.option("--budget-usd", type=float)
@click.option("--brief", type=click.Choice(config.BRIEFS))
@click.option("--brief-text", help="Brief text to save in dira/BRIEF.md.")
@click.option("--remember", is_flag=True, help="Save the runner and models as machine defaults.")
@click.option("--force-pipeline", is_flag=True, help="Overwrite an existing dira/pipeline.py.")
@click.option("--home")
def setup(home: str | None, force_pipeline: bool, classes: str, colors: str | None, **kw) -> None:
    """Save settings, create dira/pipeline.py if needed, and prepare the image."""
    from dira import mcp_server, pipelinefile

    os.environ["DIRA_HOME"] = str(_home(home))  # what `home()` reads
    out = mcp_server.setup(
        classes=[c.strip() for c in classes.split(",") if c.strip()],
        colors=[c.strip() for c in colors.split(",")] if colors else None,
        **kw,
    )
    if force_pipeline:
        out["pipeline_written"] = pipelinefile.write_template(config.load(_home(home)), force=True)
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
    from dira.project import Project

    project = Project(Path(root))
    if not holds_lock and not runctl.hold(project.root):
        raise click.ClickException(f"already running (pid {runctl.read_pid(project.root)})")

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
    """Show progress and history for the configured run."""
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


@main.command()
@click.option("--out", type=click.Path(file_okay=False), default="dira-demo")
@click.option("--size", type=int, default=512)
def demo(out: str, size: int) -> None:
    """Create a small synthetic GeoTIFF and a ready-to-use dira/ folder."""
    from dira import demo as _demo

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    image = _demo.make_world(root / "demo.tif", size=size)
    cfg = _demo.write_project(root / "dira", image)
    click.echo(f"wrote {image} and {cfg.project_dir}/{{config.toml, pipeline.py}}")
    click.echo(f"next: cd {root} && dira check && dira run --detach && dira status --wait")


@main.command()
@click.option("--runner", "name", required=True, type=click.Choice(["copilot", "claude", "codex"]))
@click.option("--model")
@click.option("--judge-model")
@click.option("--labelers", type=int, default=1)
@click.option("--out", type=click.Path(file_okay=False))
def smoke(
    name: str, model: str | None, judge_model: str | None, labelers: int, out: str | None
) -> None:
    """Test a real coding CLI with one small iteration on the demo image.

    This runs labelers and one judge through the full workflow and incurs usage costs.
    """
    import shutil

    from dira import demo as _demo
    from dira import loop, runctl
    from dira.agents import runner
    from dira.core import read_json
    from dira.project import Project

    root = Path(out or Path.home() / ".cache" / "dira" / "smoke" / name)
    if out and root.exists() and any(root.iterdir()):  # only DIRA's own cache is replaced
        raise click.UsageError(f"{root} exists and is not empty")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    image = _demo.make_world(root / "demo.tif", size=256)
    cfg = _demo.write_project(root / "dira", image, labelers=labelers, max_iters=1)
    config.save(
        root / "dira", runner={"name": name, "labeler_model": model, "judge_model": judge_model}
    )
    cfg = config.load(root / "dira")
    loop.create(cfg.run_root, cfg)
    project = Project(cfg.run_root)
    click.echo(f"runner {name}, model {project.k['model']}, judge {project.k['judge_model']}")
    try:
        res = loop.iterate(project)
    except Exception as exc:  # the job diagnostics below are the point of a smoke test
        click.echo(f"iteration failed: {type(exc).__name__}: {exc}")
        res = {"label": None}
    for d in sorted((cfg.run_root / "iterations" / "000" / "runs").glob("*/*")) + [
        cfg.run_root / "iterations" / "000" / "runs" / "judge"
    ]:
        rj = d / "result.json"
        if not rj.exists():
            continue
        r = read_json(rj)
        calls = runner.tool_lines(d)
        err = runctl.tail(d / "cc.err", 3)
        click.echo(
            f"{d.parent.name}/{d.name}: ok={r['ok']} attempts={r['attempts']} "
            f"wall={r['wall_s']:.1f}s tokens={r['tokens']} cost={r['cost_usd']} "
            f"tool_calls={calls} note={r['note']!r} stderr={err}"
        )
    judge = read_json(cfg.run_root / "iterations" / "000" / "judge.json", {})
    _echo(
        {
            "label": res["label"],
            "judge": {k: judge.get(k) for k in ("score", "improve", "usd")},
            "run_root": str(cfg.run_root),
        }
    )


if __name__ == "__main__":
    main()
