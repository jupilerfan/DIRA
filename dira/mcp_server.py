# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The MCP server that helps a coding assistant design, test and run a loop that turns
imagery into a map. Its instructions are also available through the `map` prompt."""

from __future__ import annotations

import os
from inspect import cleandoc
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import Dataset, Encoder, Sampler, Trainer, config, facts, runctl, summary
from dira import check as _check
from dira.agents import runners

INSTRUCTIONS = """\
DIRA turns satellite imagery into a map without starting labels. Its loop has five parts,
all in dira/pipeline.py: one or more Datasets read the imagery, Labelers (agents on a coding
CLI) label the tasks, an Encoder turns imagery into features, a Trainer learns a map from
the labels, and Samplers pick where to label next.

Help the user design a good loop for their mapping task, then write it and test it with them.
Propose a simple design that works well, and add to it when a trial shows a need.
A run trains on few labels (labelers x iterations, often tens to a few hundred) and maps every
unit. A unit can be as small as one input pixel: labelers see it outlined inside a wider view.
The imagery can come as one file or many: by band, by date, by tile, or any other split.
Before you write pipeline.py, tell the user your design in plain words, a line or two for each
part: how the Dataset reads the imagery, which features the Encoder computes and why, the
Trainer, and what each Sampler picks. Wait for the user's yes or changes. Ask again before you
change a part. dira://contracts says what each part must provide.
Offer to write dira/BRIEF.md with the user: what the labelers should know about the area and
how to tell the classes apart, researched on the web if they want.

Pointers:
- inspect(paths) gives facts about the files and the installed CLIs.
- setup(...) saves the run settings.
- check() tests the parts in pipeline.py. Labelers and the judge need a live run.
- run(trial=true) runs a small loop of 2 or more iterations. The user picks its size.
- After a trial that works and a yes from the user, run() starts the big run.
- status(wait=true) reports each iteration. CV F1 compares the model with the agents'
  own labels; it is not map accuracy.

Never label, train or judge the map yourself. Never look for ground truth.
"""


def section(cls: type) -> str:
    """A contract section: the parent class's docstring, so the code and the contract agree."""
    name = cls.__name__
    return f"## {name} (`dira.{name}`, abstract)\n\n{cleandoc(cls.__doc__ or '')}\n"


SKELETON = """\
# DIRA interface reference

Define `build(cfg) -> dira.Pipeline` in `dira/pipeline.py`. DIRA ships the interfaces below and
no implementation of them: write each part for the task. `cfg` is a `dira.config.Config`:
`cfg["project"]` is the `[project]` section of `dira/config.toml`, `cfg.imagery` the saved
imagery paths (files, folders or patterns), `cfg.image` the first of them, `cfg.name` the run
name, and `cfg.cache_dir` a folder for caches.

Install any packages your pipeline imports in the environment that runs `dira serve`. Each job's
unit server and the detached run use that same Python interpreter.

```python
import dira


class MyDataset(dira.Dataset):
    \"\"\"How the imagery is read.\"\"\"
    def read(self, lon, lat, width_m, bands=None, times=None, px=None): ...


class MyEncoder(dira.Encoder):
    \"\"\"What describes each unit.\"\"\"
    def encode_all(self): ...           # (n_units, d) float32


class MyTrainer(dira.Trainer):
    \"\"\"What learns the map.\"\"\"
    def fit(self, X, y, w): ...         # a model with predict_proba(X)


class MySampler(dira.Sampler):
    \"\"\"Where to label next.\"\"\"
    def pick(self, ctx, n): ...         # dira.Pick items, best first


def build(cfg) -> dira.Pipeline:
    p = cfg["project"]
    data = MyDataset(...)
    return dira.Pipeline(name=cfg.name, classes=list(p["classes"]), datasets=[data],
                         encoder=MyEncoder(), trainer=MyTrainer(), samplers=[MySampler()])
```

"""
BRIEF_AND_MORE = """\
## Brief

`dira/BRIEF.md`, if present, is what every labeler reads first. Keep it under a page.

## More

dira://contracts/more covers tiled datasets: a map built tile by tile, never as one array.
"""
CONTRACTS = "\n".join(
    [SKELETON, *map(section, (Dataset, Encoder, Trainer, Sampler)), BRIEF_AND_MORE]
)
MORE = """\
# DIRA interface reference: more

## Tiled datasets

For an area too large for one array, set `tiled = True`. No array over every unit exists then:
each iteration maps whole tiles (every arrived tile, or with `[project] max_tiles = N` at most N
of them), the samplers and the judge's views pick from them, and the export writes one COG per
tile under `out/<name>/tiles/`. A tiled dataset whose tiles arrive over time overrides
`tile_ids()` (the tiles that can be read now) with `tile_index(units)` (each unit's position in
that list, -1 off it), `refresh(force=False)` (list them again; a change bumps `epoch`),
`version(row0, col0, rows, cols)` (what a box of units reads, the key of the feature cache),
`prefetch(tiles)`, and `grid_spec()` (what pins the grid between runs, saved as
`[project] grid`). Imagery is found tile by tile (`tile_mask`), never over the whole grid. The
defaults fit a grid whose every tile is there from the start.

On a tiled dataset the encoder also implements these (a tiled run never calls `encode_all`,
which may raise `NotImplementedError` there):

- `encode_box(row0, col0, rows, cols) -> (rows * cols, d) float32`: the features of a box of
  units (row-major), computed from the box alone plus whatever margin it reads itself.
- `version(row0, col0, rows, cols) -> str`: changes whenever those features would, e.g.
  `f"my-encoder-v1|{dataset.version(row0 - 1, col0 - 1, rows + 2, cols + 2)}"`.

Features are cached per tile under `cache/tiles/`, keyed by `version`. For large-scale
inference the encoder and datasets are pickled into a bundle: keep open handles out of their
state, and implement `attach(source)` on a dataset that must find its files again elsewhere.
"""
server = MCPServer("dira", instructions=INSTRUCTIONS)


def home() -> Path:
    return Path(os.environ.get("DIRA_HOME") or Path.cwd() / "dira").resolve()


@server.tool()
def inspect(paths: list[str]) -> dict:
    """Read facts about imagery files: size, bands and their descriptions, data type, coordinate
    system, resolution, bounds and tags. Each path is a file, a folder or a pattern such as
    tiles/*/s2.tif. Also return the saved settings, the installed coding CLIs, and the settings
    still missing. Call this first."""
    cfg = config.load(home())
    out = facts.inspect([cfg.path(p) for p in paths])
    if not out["n_files"]:
        raise ToolError(f"no imagery file found under {', '.join(paths)}")
    return out | {
        "saved": {"project": cfg.project, "runner": cfg["runner"]},
        "runners": runners.detect(),
        "missing": config.missing(cfg),
        "home": str(home()),
    }


@server.tool()
def setup(
    imagery: list[str] | None = None,
    classes: list[str] | None = None,
    name: str | None = None,
    unit_m: float | None = None,
    tile_m: float | None = None,
    brief_text: str | None = None,
    labelers: int | None = None,
    runner: str | None = None,
    labeler_model: str | None = None,
    effort: str | None = None,
    judge_model: str | None = None,
    max_iters: int | None = None,
    budget_usd: float | None = None,
) -> dict:
    """Save the run settings to dira/config.toml. Values not given keep their saved value.

    `imagery` lists the files, folders or patterns that the Datasets in dira/pipeline.py read.
    `unit_m` (the map's pixel) and `tile_m` (the tile that cross-validation holds out whole)
    are in meters; pipeline.py reads them from cfg. `labelers` is the number of Labelers for
    each iteration. `brief_text` saves dira/BRIEF.md, the labelers' brief. Other keys of
    dira/config.toml (colors, a description of the imagery, the judge every N iterations) can
    be edited in the file.
    Return the cost estimate of the big run and the next step.
    """
    if classes is not None and len(classes) < 2:
        raise ToolError("give at least two classes")
    h = home()
    if brief_text:
        h.mkdir(parents=True, exist_ok=True)
        (h / config.BRIEF).write_text(brief_text.strip() + "\n")
    project = {
        "imagery": imagery,
        "classes": [c.strip() for c in classes] if classes else None,
        "name": name,
        "unit_m": unit_m,
        "tile_m": tile_m,
        "labelers": labelers,
        "max_iters": max_iters,
        "budget_usd": budget_usd,
    }
    run = {
        "name": runner,
        "labeler_model": labeler_model,
        "judge_model": judge_model,
        "effort": effort,
    }
    saved = {k: v for k, v in project.items() if v is not None}
    will = config.Config(h, config.merge(config.load(h).data, {"project": saved}))
    if not will.imagery or not will.project.get("classes"):
        raise ToolError("give imagery and classes on the first setup")
    if runctl.locked(will.run_root):
        raise ToolError(f"run '{will.name}' is live: stop() before changing its setup")
    config.save(h, project=project, runner=run)
    cfg = config.load(h)
    try:
        k = config.constants_for(cfg)
    except ValueError as exc:
        raise ToolError(f"dira/config.toml: {exc}") from exc
    warnings = [f"{p} matches no file" for p in cfg.imagery if next(facts.files(p), None) is None]
    if (cfg.run_root / "project.json").exists():
        warnings.append(
            f"run '{cfg.name}' exists and keeps the settings it was created with; run() "
            "resumes it, setup(name=...) starts a new run"
        )
    if not cfg.pipeline_path.exists():
        todo = "write dira/pipeline.py (see dira://contracts), then check()"
    else:
        todo = "check()"
    return {"estimate_usd": summary.estimate_usd(k), "warnings": warnings, "next": todo}


@server.tool()
def check() -> dict:
    """Test the parts in dira/pipeline.py one by one: the Datasets, the Encoder, the Trainer
    with fake labels, and the Samplers. Report the grid, the timings, the first part that
    failed, and the parts only a live run tests."""
    cfg = config.load(home())
    if not cfg.pipeline_path.exists():
        raise ToolError("no dira/pipeline.py yet: write it (see dira://contracts), then check()")
    return _check.check(cfg)


@server.tool()
def run(
    trial: bool = False,
    iters: int | None = None,
    labelers: int | None = None,
    labeler_model: str | None = None,
    judge_model: str | None = None,
    effort: str | None = None,
) -> dict:
    """Start or resume a run in a detached process and return at once. Follow it with
    status(wait=true).

    With `trial`, start a new small run of the same pipeline.py, `<name>-trial`: `iters`
    (2 by default, 2 or more), `labelers` (2 by default), and optionally another model or
    effort. The judge reviews every trial iteration. Without `trial`, start or resume the big
    run; `iters` caps this start, and the other values are trial only.
    """
    cfg = config.load(home())
    if not cfg.pipeline_path.exists():
        raise ToolError("no dira/pipeline.py yet: write it, then check()")
    if not trial and any(v is not None for v in (labelers, labeler_model, judge_model, effort)):
        raise ToolError("labelers, models and effort of the big run are setup values")
    try:
        if trial:
            cfg = config.trial(cfg, iters, labelers, labeler_model, judge_model, effort)
            iters = None
        return runctl.start(cfg, iters, fresh=trial)
    except (RuntimeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def status(wait: bool = False, timeout_s: int = 110) -> dict:
    """Return the state of the run started last (the trial or the big run) and its latest
    iteration: labels, CV F1, the judge's score and note, and its cost.

    With `wait`, return when the next iteration finishes, the run ends, or `timeout_s` passes.
    """
    return runctl.status(config.load(home()), wait=wait, timeout_s=float(timeout_s))


@server.tool()
def stop() -> dict:
    """Stop the run started last and keep finished jobs. Call run() to resume."""
    return runctl.stop(config.load(home()))


@server.resource("dira://contracts", mime_type="text/markdown")
def contracts() -> str:
    """Read the component interfaces and a pipeline.py example."""
    return CONTRACTS


@server.resource("dira://contracts/more", mime_type="text/markdown")
def contracts_more() -> str:
    """Read the interface of tiled datasets."""
    return MORE


@server.prompt(name="map", description="Map imagery with DIRA, starting without labels")
def map_prompt(imagery: str) -> str:
    return f"Map {imagery} with DIRA.\n\n{INSTRUCTIONS}"


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
