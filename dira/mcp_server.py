# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The MCP server that guides a coding assistant from a GeoTIFF to a class map.

It provides six tools and workflow instructions, also available through the `map` prompt.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import check as _check
from dira import config, pipelinefile, raster, runctl
from dira.agents import runners

INSTRUCTIONS = """\
DIRA turns one GeoTIFF into a class map without a starting set of labels. Agents label
locations through your coding CLI. A random forest learns from those labels, a judge reviews
the map, and a sampler selects more locations to label.

Project state is stored in ./dira: config.toml, pipeline.py, BRIEF.md, cache/, runs/<name>/, and
out/<name>/. The server provides six tools. The dira://contracts resource explains the Dataset,
Encoder, Trainer, and Sampler interfaces, with a pipeline.py example and the brief format.

Follow these steps in order:

1. Call inspect(image). The result includes image details and these fields: `suggest` for the
   recommended unit size, cell size, grid, labelers, and iterations; `stack` when the GeoTIFF
   is a multi-date stack (its dates and bands); `user_defaults` for the machine's settings;
   `effective` for defaults combined with machine and project settings; `runners` for installed
   CLIs; and `missing` for settings you must ask about.
2. Ask ONE question and get ONE confirmation. Ask for class names and how to brief the labelers.
   With `research`, research the area, season, and ways to tell the classes apart on the web,
   then write dira/BRIEF.md. With `provided`, use text from the user. With `infer`, the default,
   work from the imagery alone. Show the defaults for all other settings: unit size, labelers
   per iteration, iterations, iterations per epoch (the judge reviews the map once per epoch;
   0 turns it off), runner, models, encoder, trainer, and a one-sentence description of the
   imagery. The unit is the output map's pixel. By default it is one input pixel, so the map
   has the input's resolution; say this in plain words with `suggest.unit_m` and
   `suggest.n_units`, and have the user confirm it or choose a coarser unit. When
   `suggest.unit_source` is `capped`, one pixel per unit would exceed the 4 million unit limit
   and `suggest.unit_px` is the finest grid that fits: say so. Also state the cell with
   `suggest.cell_m`, `suggest.cell_units`, and `suggest.n_cells`: the block of units the loop
   opens for labeling and groups for cross-validation, about a quarter of the image by default.
   Have the user confirm it or set `cell_m`. `given` in `unit_source` or `cell_source` means
   the value comes from dira/config.toml. When `stack` is set, say the image has
   `stack.n_times` dates x B bands, name the first and last date, and say labelers read a
   per-date table and can compute indices with `expression`; pass `times` and `bands` to setup
   only to override a wrong detection. When `suggest.warning` is set, the pixel encoder's
   feature file would be very large: propose the coarser unit. Change the other defaults only
   if the user objects. Offer `remember` if the runner or models differ from the machine
   defaults.
3. Call setup(...) with the confirmed values. It saves dira/config.toml and creates
   dira/pipeline.py, keeping that file if it already exists. Passing brief_text also writes
   dira/BRIEF.md. When needed, setup prepares a tiled GeoTIFF with lower-resolution previews
   (overviews) in dira/cache. With brief=research, write dira/BRIEF.md before continuing. Use
   the format in dira://contracts.
4. Call check(). Fix dira/pipeline.py until ok is true, and report the timings. Put custom datasets,
   encoders, trainers, and samplers in pipeline.py. Built-in components are in `dira`; their
   interface requirements are in dira://contracts. Call check() again after every edit.
5. Call run(). It starts a detached process and returns immediately. Never label, train, or
   judge the map yourself.
6. Keep calling status(wait=true). Each call returns when an iteration finishes, the run ends,
   or about 110 seconds pass. After each call, give the user a two-line update with the
   iteration, label count, judge score and note (only on the iteration that closes an epoch),
   and spending. Also say that dira/out/<name>/ has been updated with map.tif, labels.geojson,
   report.md, and diagnostics.html. CV F1 measures cross-validation against the agents' own
   labels, not independent map accuracy. Continue until the run finishes, stops, or reports an
   error. Call stop() only when the user asks.
7. Summarize dira/out/<name>/report.md. Point the user to map.tif, which they can open in QGIS,
   labels.geojson, and diagnostics.html, a page for the browser that replays what the agents
   wrote to the shared memory and shows where the run's time went. Calling run() for an
   existing run resumes it where it stopped, with the settings it was created with; a new
   `name` in setup starts a fresh run.

Never look for or read ground truth (independently verified labels). Never edit files under
dira/runs.
"""
CONTRACTS = """\
# DIRA interface reference

Define `build(cfg) -> dira.Pipeline` in `dira/pipeline.py`. The `cfg` argument is a
`dira.config.Config` object. Use `cfg["project"]` to read the `[project]` section of
`dira/config.toml`. It also provides `cfg.image`, `cfg.name`, and `cfg.cache_dir`.

Install any packages your pipeline imports in the environment that runs `dira serve`. Each job's
unit server and the detached run use that same Python interpreter.

```python
from dira import Pipeline, PixelStatsEncoder, RandomForestTrainer, RasterDataset, UncertaintySampler


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(cfg.image, unit_m=p.get("unit_m"), cell_m=p.get("cell_m"),
                         times=p.get("times"), bands=p.get("bands"),
                         description=p.get("description", ""), stretch=p.get("stretch", "auto"),
                         cache_dir=cfg.cache_dir)
    return Pipeline(name=cfg.name, classes=list(p["classes"]), colors=list(p.get("colors", [])),
                datasets=[data], encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir),
                trainer=RandomForestTrainer(), sampler=UncertaintySampler())
```

## Dataset (`dira.Dataset`, abstract)

A dataset describes the imagery and provides methods to read it. Mapping units form a square
grid, with `side` rows and `side` columns. Each unit is `unit_m` meters across. Its
ID is `row * side + col`, with row 0 at the top.

Define these attributes:

- `name`: the dataset name.
- `description`: the first sentence agents read about the imagery.
- `bands: dict[str, str]`: band names and their descriptions.
- `times: list[str] | None`: labels of the time axis, one per step, or `None` for static data.
  When set, the `read` tool gains `period` and `stat`, tables show one row per step, and
  images default to the steps `default_times` returns.
- `unit_m: float`: the width of a mapping unit in meters.
- `true_color: tuple[str, str, str] | None`: the bands used for the default color image.
- `stretch`: the `(lo, hi)` display range for true color.
- `unit_cell`: an integer array of shape `(n_units,)` that assigns each unit to a cell.
- `cells`: a list of dictionaries with `id`, `row`, and `col` for each cell.
- `unit_xy`: unit centers in meters, as a `float32` array of shape `(n_units, 2)`, or `None`.
- `side: int`: the number of units along each side of the grid.
- `valid`: a Boolean array of shape `(n_units,)`, or `None` when all units are valid. The loop
  only samples, maps, and scores units that have imagery.
- `crs`: the coordinate reference system used to write the map.

Provide these methods:

- `window(unit, width_m, times) -> (T, B, H, W) float32`: read a square window centered on the
  unit and `width_m` meters across. Return bands in `bands` order and NaN where data is
  missing. `times` holds 0-based indices into `times`, or `None` for every step; `T` is the
  number of steps read, 1 for static data.
- `region(fx0, fy0, fx1, fy1, out_px, times) -> (T, B, out_px, out_px) float32`: read a box
  defined as fractions of the grid. The x direction runs right and y runs down. Resize the
  result to `out_px` pixels per side, using overviews.
- `lonlat(unit) -> (lon, lat) | None`: return the unit's longitude and latitude, if known.
- `unit_transform()`: return the transform for writing a raster with one pixel per unit.
- `grid_shape()`: return the `(rows, cols)` of the grid that contain data.
- `default_times(unit) -> list[int]`: the steps an image shows when the agent gives no
  `period`; the judge and the region views use them too. Static data returns `[]`.
- `quality(unit) -> dict[str, Sequence] | None`: extra per-step table columns, each of length
  `T`, such as scene counts or cloud-free shares; `None` for none.

The built-in `dira.RasterDataset` reads one GeoTIFF, static or a time-major stack: T time
steps x B bands, plane `t * B + b + 1`. It detects a stack from the JSON tags `times` (or
`biweeks`) and `bands`, or from band descriptions named `"{time}_{band}"` where the same B
band suffixes repeat for each time; `times=` and `bands=` override that. For a stack it
picks the most imaged step as the default view, reports each step's imaged share in a
`valid` column, and reads the view step's true color for the judge. Override `plane_index(t, b)`
for another plane order, `step_shares()` to rank the steps from a quality tag instead of the
mask, `planes(arr)` to scale raw values, and `quality(unit)` for other columns;
`docs/examples/pipeline_s2_stack.py` does the last three for Sentinel-2 stacks.
`PixelStatsEncoder` uses every plane, so a stack's features hold the whole series.
`DinoV2Encoder` sees the view step only.

For other raster layouts, subclass `dira.GridDataset`. Set `unit_px` (the unit width in
pixels) and `fill`, implement `src_for(t)` to return a rasterio handle, and implement
`planes(arr)`. Call `super().__init__(unit_cell, unit_xy, valid, cells, side, cells_side)` to
initialize it.

If you read rasters without these helpers, hold `dira.IO_LOCK` during each read. MCP tool calls
run on threads, and GDAL handles are not thread-safe.

## Encoder

Provide `encode_all()`, which returns a `float32` array of shape `(n_units, d)`: one row per
unit and one column per feature. NaN values are allowed; training replaces them with median
values.

For large rasters, return a `numpy.memmap` so the array can be read from disk without loading
it all into memory. `dira.SubprocessEncoder` runs a `python -m ...` command that writes a
`.npy` file, then opens it as a memory-mapped array. Use it for any encoder that needs PyTorch.
PyTorch must never load in the main DIRA process.

## Trainer

Provide `fit(X, y, w) -> model`. The model must provide `predict_proba(X) -> (n, k)`, returning
one probability per sample and class.

The `y` array contains consecutive class codes from 0 to k-1 for the classes present in this
fit. The `w` array contains one weight per sample: the class-balance weight multiplied by the
labeler's confidence.

The default is `dira.RandomForestTrainer()`. You can also wrap a scikit-learn classifier that
accepts `sample_weight`.

## Sampler

Provide `pick(where, candidates, n) -> list[int]`. Return up to `n` different unit IDs from
`candidates`, which contains valid, unlabeled units that are not already queued.

The `ctx` argument is a `dira.SampleContext` object with these fields: `map_class` (-1 means
unmapped), `uncertainty` (1 minus the highest class probability), `features`, `unit_xy`,
`min_sep_m`, and `rng` (a random number generator seeded for each iteration).

`dira.UncertaintySampler` (the default) takes the least certain units of each predicted class;
`dira.DiversitySampler` takes the unit nearest each cluster centre of the candidates' features.

The loop keeps only distinct units from the candidate list, up to `n`. Judge goals and reviews
of possible labeling mistakes also contribute to each batch. Those mechanisms are fixed and
cannot be replaced by a custom sampler; the `[ablation]` section of dira/config.toml, described
in the README, can turn them off for controlled experiments.

## Brief (dira/BRIEF.md)

Keep the brief under one page and use these two sections. Every labeler reads it before
labeling its first location.

```
# Area brief
One paragraph about the region's landscape, season, and land use when the imagery was taken.
# Labeling heuristics
One line per class: how it looks in these bands at this resolution, and similar-looking classes.
```
"""
JOB_USD = {"gpt-6-astra": (0.17, 0.40)}  # (labeler job, judge job) from the 2026-09 runs

server = MCPServer("dira", instructions=INSTRUCTIONS)


def home() -> Path:
    return Path(os.environ.get("DIRA_HOME") or Path.cwd() / "dira").resolve()


def _estimate(k: dict) -> float | None:
    rates = JOB_USD.get(str(k.get("model")))
    if rates is None:
        return None
    epoch = int(k["iters_per_epoch"])
    judges = k["max_iters"] // epoch if epoch > 0 else 0
    return round(k["batch_size"] * k["max_iters"] * rates[0] + judges * rates[1], 2)


@server.tool()
def inspect(image: str) -> dict:
    """Read GeoTIFF details: size, bands, coordinate system, resolution, and tiling.

    Suggest a unit size (one input pixel unless the grid would exceed the unit limit), cell
    size, grid, labeler count, and iteration count. Also return settings saved
    in dira/config.toml, machine defaults, and installed coding CLIs. Always call this first.
    """
    cfg = config.load(home())
    path = Path(image).expanduser()
    if not path.is_absolute():
        path = (home().parent / path).resolve()
    if not path.exists():
        raise ToolError(f"{path} does not exist")
    try:
        facts = raster.inspect(path, cfg.project.get("unit_m"), cfg.project.get("cell_m"))
    except Exception as exc:
        raise ToolError(f"cannot read {path}: {exc}") from exc
    return facts | {
        "user_defaults": cfg.layers.get("user", {}),
        "effective": {"project": cfg.project, "runner": cfg["runner"]},
        "runners": runners.detect(),
        "missing": config.missing(cfg),
        "home": str(home()),
    }


@server.tool()
def setup(
    image: str,
    classes: list[str],
    description: str | None = None,
    unit_m: float | None = None,  # None: one input pixel per unit
    cell_m: float | None = None,  # None: automatic
    times: list[str] | None = None,  # None: detect a multi-date stack from the GeoTIFF
    bands: list[str] | None = None,  # None: band names from the GeoTIFF
    labelers: int | None = None,
    max_iters: int | None = None,
    iters_per_epoch: int | None = None,
    colors: list[str] | None = None,
    name: str | None = None,
    encoder: str | None = None,
    trainer: str | None = None,
    runner: str | None = None,
    labeler_model: str | None = None,
    judge_model: str | None = None,
    budget_usd: float | None = None,
    brief: Literal["infer", "provided", "research"] | None = None,
    brief_text: str | None = None,
    remember: bool = False,
) -> dict:
    """Save confirmed settings to dira/config.toml and prepare the project.

    Create dira/pipeline.py from built-in components, but keep it if it already exists. If the
    image lacks tiles or overviews, prepare a GeoTIFF with both in dira/cache. `unit_m` is the
    map pixel and `cell_m` the labeling block, both in meters. `times` and `bands` name the
    dates and bands of a multi-date stack when detection gets them wrong. `iters_per_epoch`
    is how often the judge reviews the map (default min(max_iters, 3); 0 never). Set `brief` to
    infer, provided, or research. Pass `brief_text` to write dira/BRIEF.md. Set `remember` to
    save the runner and models as machine-wide defaults. Return the grid details, loop
    constants, and a cost estimate.
    """
    if len(classes) < 2:
        raise ToolError("give at least two classes")
    h = home()
    brief_path = h / config.BRIEF
    if brief_text:
        h.mkdir(parents=True, exist_ok=True)
        brief_path.write_text(brief_text.strip() + "\n")
        brief = brief or "provided"
    if brief == "provided" and not brief_path.exists():
        raise ToolError("brief=provided needs brief_text (or an existing dira/BRIEF.md)")
    project = {
        "image": image,
        "classes": [c.strip() for c in classes],
        "description": description.strip() if description else None,
        "brief": brief,
        "unit_m": unit_m,
        "cell_m": cell_m,
        "times": times,
        "bands": bands,
        "labelers": labelers,
        "max_iters": max_iters,
        "iters_per_epoch": iters_per_epoch,
        "colors": colors,
        "name": name,
        "encoder": encoder,
        "trainer": trainer,
        "budget_usd": budget_usd,
    }
    run = {"name": runner, "labeler_model": labeler_model, "judge_model": judge_model}
    saved = {k: v for k, v in project.items() if v is not None}
    will = config.Config(h, config.merge(config.load(h).data, {"project": saved}))
    if runctl.locked(will.run_root):
        raise ToolError(f"run '{will.name}' is live: stop() before changing its setup")
    config.save(h, project=project, runner=run)
    cfg = config.load(h)
    if remember:  # the resolved choice, so the machine defaults never hold an empty table
        config.save(config.USER_PATH.parent, runner=dict(cfg["runner"]))
    if not cfg.image.exists():
        raise ToolError(f"{cfg.image} does not exist")
    t0 = time.time()
    prepared = raster.prepare(cfg.image, cfg.cache_dir)
    written = pipelinefile.write_template(cfg)
    unit_m_resolved: float | None = None
    try:
        pipeline = pipelinefile.load_pipeline(cfg)
        ds = pipeline.dataset
        unit_m_resolved = float(ds.unit_m)
        grid = {
            "side": int(ds.side),
            "unit_m": float(ds.unit_m),
            "n_units": int(ds.n_units),
            "cell_m": float(ds.cell_m),
            "n_cells": len(ds.cells),
            "valid_share": 1.0 if ds.valid is None else round(float(ds.valid.mean()), 3),
        }
    except Exception as exc:
        grid = {"error": f"{type(exc).__name__}: {exc}"}
    k = config.constants_for(cfg, unit_m_resolved)
    todo = "check"
    if config.brief_pending(cfg):
        todo = "write dira/BRIEF.md (area brief and labeling heuristics), then check"
    out = {
        "config": str(h / "config.toml"),
        "brief": cfg.project.get("brief", "infer"),
        "brief_path": str(brief_path) if brief_path.exists() else None,
        "remembered": bool(remember),
        "pipeline": str(cfg.pipeline_path),
        "pipeline_written": written,
        "image": str(prepared),
        "prepared_s": round(time.time() - t0, 1),
        "grid": grid,
        "constants": k,
        "estimate_usd": _estimate(k),
        "next": todo,
    }
    if (cfg.run_root / "project.json").exists():
        out["note"] = (
            f"run '{cfg.name}' exists and keeps the settings it was created with; "
            "run() resumes it, setup(name=...) starts a new run"
        )
    return out


@server.tool()
def check() -> dict:
    """Check that dira/pipeline.py meets the interface requirements.

    Check dataset array shapes and read times, encoder output and runtime, and trainer fitting
    with fake labels. Fix pipeline.py until `ok` is true.
    """
    cfg = config.load(home())
    if not cfg.pipeline_path.exists():
        raise ToolError("no dira/pipeline.py yet: run setup first")
    return _check.check(cfg)


@server.tool()
def run(iters: int | None = None) -> dict:
    """Start or resume the configured project in a detached process and return immediately.

    Follow its progress by calling status(wait=true).
    """
    cfg = config.load(home())
    if not cfg.pipeline_path.exists():
        raise ToolError("no dira/pipeline.py yet: run setup and check first")
    try:
        return runctl.start(cfg, iters)
    except RuntimeError as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def status(wait: bool = False, timeout_s: int = 110) -> dict:
    """Return the run's progress and history: labels, CV F1, judge score, and cost per iteration.

    With `wait`, return when the next iteration finishes, the run ends, or `timeout_s` passes.
    """
    return runctl.status(config.load(home()), wait=wait, timeout_s=float(timeout_s))


@server.tool()
def stop() -> dict:
    """Stop the detached run and keep finished jobs. Call run() to resume."""
    return runctl.stop(config.load(home()))


@server.resource("dira://contracts", mime_type="text/markdown")
def contracts() -> str:
    """Read the component interfaces, a pipeline.py example, and the labeler brief format."""
    return CONTRACTS


@server.prompt(name="map", description="Map one GeoTIFF with DIRA, starting without labels")
def map_prompt(image: str) -> str:
    return f"Map {image} with DIRA.\n\n{INSTRUCTIONS}"


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
