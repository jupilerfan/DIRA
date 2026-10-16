# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The MCP server that helps a coding assistant design, test and run a loop that turns
imagery into a map. Its instructions are also available through the `map` prompt."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import check as _check
from dira import config, facts, runctl, summary
from dira.agents import runners

INSTRUCTIONS = """\
DIRA turns satellite imagery into a map without starting labels. Its loop has five parts,
all in dira/pipeline.py: one or more Datasets read the imagery, Labelers (agents on a coding
CLI) label the tasks, an Encoder turns imagery into features, a Trainer learns a map from
the labels, and Samplers pick where to label next.

Help the user design a good loop for their mapping task, then write it and test it with them.
The imagery can come as one file or many: by band, by date, by tile, or any other split.
Before you write pipeline.py, tell the user your design in plain words, a line or two for each
part: how the Dataset reads the imagery, which features the Encoder computes and why, the
Trainer, and what each Sampler picks. Wait for the user's yes or changes. Ask again before you
change a part. dira://contracts says what each part must provide.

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
CONTRACTS = """\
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


class MyEncoder:
    \"\"\"What describes each unit.\"\"\"
    def encode_all(self): ...           # (n_units, d) float32


class MyTrainer:
    \"\"\"What learns the map.\"\"\"
    def fit(self, X, y, w): ...         # a model with predict_proba(X)


class MySampler:
    \"\"\"Where to label next.\"\"\"
    def pick(self, ctx, n): ...         # dira.Pick items, best first


def build(cfg) -> dira.Pipeline:
    p = cfg["project"]
    data = MyDataset(...)
    return dira.Pipeline(name=cfg.name, classes=list(p["classes"]), datasets=[data],
                         encoder=MyEncoder(), trainer=MyTrainer(), samplers=[MySampler()])
```

## Dataset (`dira.Dataset`, abstract)

A dataset declares the imagery and reads it around a WGS84 point, so datasets need not share a
grid: a basemap, another period or another region read the same way. Every point is longitude
first.

Every dataset declares these attributes:

- `description`: the first sentence agents read about the imagery.
- `bands: dict[str, str]`: band names and their descriptions, in the order `read` returns them.
- `unit_m: float`: the width of the square a read averages and outlines, in meters. For the
  pipeline's own imagery it is also the map's pixel.

The pipeline's own imagery (the first dataset) also says where the map lies:

- `crs`: the coordinate reference system the map is written in.
- `bounds: (west, south, east, north)`: the area to map, in `crs` units.

Optional, with defaults: `name` (the `dataset` a read call names; the lower-case class name),
`times: list[str] | None` (the time axis, each an ISO date `"2025-07-16"` or an ISO interval
`"2025-07-16/2025-07-31"` for a composite; when set, the `read` tool gains `period`, which takes
dates and ranges of dates, and `stat`, and tables and images show every date unless the agent
picks some),
`true_color: tuple[str, str, str] | None` (bands of the default image; `None` shows the first
band in grayscale), `stretch: (lo, hi) | None` (the fixed display range of true color; `None`
stretches each image to its 2..98 percentiles), `tile_m: float` (the width of the tiles
cross-validation holds out whole; at most 32 units by default), and `site_only: bool`
(`True`: labelers read it only at their own site, e.g. a label map of another year).

Implement one method:

- `read(lon, lat, width_m, bands=None, times=None, px=None) -> (T, len(bands), H, W) float32`: a
  square centered on the WGS84 point, `width_m` meters across, NaN where data is missing.
  `bands` names the bands to return, in that order (`None`: every band). `times` holds 0-based
  indices into `times` (`None`: every step; static data returns `T = 1`). `px` is the pixels
  per side of the result (`None`: the native resolution); the judge's views and the explore
  views ask for wide squares at `px` = 448, so serve them from overviews.

DIRA does the rest. It evaluates formulas such as NDVI, asking `read` only for the bands they
use. It lays the map's grid over `bounds`: units of `unit_m`, `grid_shape() -> (rows, cols)`
of them, padded to a square of whole tiles. It finds the units with imagery with one
low-resolution read per tile, and it gives `n_units`, `n_tiles`, `tile_units`, `tile_ids()`,
`tile_of(units)` (the id of each unit's tile, `r{row}c{col}`), `units_of_tiles(tiles)` (their
valid units), `unit_xy` (unit centers) and `center(unit)` (its WGS84 point, where reads at the
unit go). A dataset can add methods of its own; DIRA does not call them.

```python
import math

import numpy as np
from rasterio.warp import transform
from dira import Dataset


class Noise(Dataset):
    description = "Synthetic three-band noise, 10 m units, UTM zone 18N."
    bands = {"r": "red", "g": "green", "b": "blue"}
    unit_m = 10.0
    true_color = ("r", "g", "b")
    crs = "EPSG:32618"
    bounds = (400000.0, 4299360.0, 400640.0, 4300000.0)

    def __init__(self):
        self.img = np.random.default_rng(0).random((3, 64, 64), dtype=np.float32)

    def read(self, lon, lat, width_m, bands=None, times=None, px=None):
        (x,), (y,) = transform("EPSG:4326", self.crs, [lon], [lat])
        west, _, _, north = self.bounds
        n = max(1, round(width_m / self.unit_m))  # pixels across
        col0 = math.floor((x - west) / self.unit_m - n / 2 + 0.5)
        row0 = math.floor((north - y) / self.unit_m - n / 2 + 0.5)
        img = self.img[[list(self.bands).index(b) for b in bands or self.bands]]
        out = np.full((len(img), n, n), np.nan, np.float32)
        r = slice(max(row0, 0), min(row0 + n, 64))
        c = slice(max(col0, 0), min(col0 + n, 64))
        out[:, r.start - row0 : r.stop - row0, c.start - col0 : c.stop - col0] = img[:, r, c]
        if px:  # nearest neighbour to px x px
            i = np.arange(px) * n // px
            out = out[:, i][:, :, i]
        return out[None]
```

Hold `dira.IO_LOCK` during each read of a raster file. MCP tool calls run on threads, and GDAL
handles are not thread-safe.

### Tiled datasets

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

On a tiled dataset the encoder implements, besides or instead of `encode_all`:

- `encode_box(row0, col0, rows, cols) -> (rows * cols, d) float32`: the features of a box of
  units (row-major), computed from the box alone plus whatever margin it reads itself.
- `version(row0, col0, rows, cols) -> str`: changes whenever those features would, e.g.
  `f"my-encoder-v1|{dataset.version(row0 - 1, col0 - 1, rows + 2, cols + 2)}"`.

Features are cached per tile under `cache/tiles/`, keyed by `version`. For large-scale
inference the encoder and datasets are pickled into a bundle: keep open handles out of their
state, and implement `attach(source)` on a dataset that must find its files again elsewhere.

## Encoder

Provide `encode_all()`, which returns a `float32` array of shape `(n_units, d)`: one row per
unit and one column per feature. NaN values are allowed; training replaces them with median
values.

For large rasters, return a `numpy.memmap` so the array can be read from disk without loading
it all into memory. PyTorch must never load in the main DIRA process (its OpenMP clashes with
scikit-learn's): run such an encoder as a `python -m ...` command that writes a `.npy` file, and
memory-map that file.

## Trainer

Provide `fit(X, y, w) -> model`. The model must provide `predict_proba(X) -> (n, k)`, returning
one probability per sample and class.

The `y` array contains consecutive class codes from 0 to k-1 for the classes present in this
fit. The `w` array contains one weight per sample: the class-balance weight multiplied by the
labeler's confidence.

A scikit-learn classifier that accepts `sample_weight` fits as it is.

## Sampler

Provide `pick(ctx, n) -> list[Pick]`: places to label next, best first. Return `n` or more;
DIRA keeps the first `n` it can use and skips the rest: a unit without imagery, in a held-out
tile, already queued or picked, or already labeled (unless the pick asks for a review).

A `dira.Pick` is one task:

- `location`: a unit id, the row of `ctx.predicted_probs` and `ctx.features`, to label there.
- `path`: with no location, an area to search, as quadrant digits from the whole region
  (1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right; `"2/4"`; `""` is the whole region).
  The labeler zooms in and pins one unit with `claim_task`.
- `meta`: extra fields of the task line. An area needs `meta["hint"]`, the sentence the labeler
  reads; `meta["review"] = True` asks the labeler to review the label at the location.

Every task names the sampler that posted it (its class name).

The `ctx` argument is a `dira.SampleContext` with `predicted_probs` (`(n_units, n_classes)`, NaN
where nothing is mapped: argmax is the class, 1 minus the max the uncertainty), `features`, `rng`
(seeded for each iteration), `labels` (every label so far, one row each: `unit`, `label`,
`confidence`, `reason`, `iteration`, ...), and `project`: the whole run, for anything else
(config `project.k`, the dataset `project.pipeline.dataset`, memory, files). `project` is `None`
inside `check`, where a sampler that needs it returns nothing. Put a sampler's own settings, such
as a minimum distance, in its constructor. `dira.samplers.open_units(ctx)` lists the mapped units
a new task can go to.

```python
from dira import Pick
from dira.samplers import open_units


class MostConfidentWater:
    def pick(self, ctx, n):
        units = open_units(ctx)
        p = ctx.predicted_probs[units][:, 0]  # class 0: water
        return [Pick(int(u)) for u in units[(-p).argsort()][: 2 * n]]
```

`Pipeline.samplers` is a list. After each training step the loop asks each sampler in order for
the batch slots that remain. A sampler that runs inside the loop's agents can use the run:

- A judging sampler sets `judge = True` and returns `dira.judge.picks(ctx.project, n)`. On the
  iteration that closes an epoch (`[project] iters_per_epoch`, default `min(max_iters, 3)`; 0
  never), a sub-agent using `[runner] judge_model` scores `n_panels` paired imagery-and-map
  views from 1 to 10, writes judge.json, saves its findings to memory, and posts up to three
  areas whose hint says what to look for.
- `ctx.project.it_dir() / "oof.parquet"` holds the out-of-fold predictions of the labeled
  units (`unit`, `label`, `predicted`, `confidence`): a sampler can post reviews of the labels
  the model disputes.

## Practice (optional)

`Pipeline(practice=...)` gives labelers the `practice` and `answer_practice` tools: a labeler
who cannot decide between classes gets a place of another period whose class is known, reads
it, answers, and sees the class. One call is one place, with no limit. A practice is any object
with:

- `imagery: Dataset`: what `read` serves at a practice place (and only there), e.g. last
  season's stack.
- `period: str`: how the labeler hears that period, e.g. `"2024"`.
- `find_place(classes, rng, avoid) -> (lon, lat, class)`: a WGS84 place whose class is one of
  `classes` (answer names, lower case), far enough from `avoid` (the labeler's site) not to
  share its field, and that class.

Each try goes to `practice.jsonl` in the job's run directory. `[ablation] practice = false`
withholds the tools.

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
    brief: Literal["infer", "research"] | None = None,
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
    each iteration. `brief` is infer (from the imagery) or research (then write dira/BRIEF.md);
    `brief_text` saves the user's own brief. Other keys of dira/config.toml (colors, a
    description of the imagery, the judge every N iterations) can be edited in the file.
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
        "brief": "provided" if brief_text else brief,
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
    if config.brief_pending(cfg):
        todo = "write dira/BRIEF.md (an area brief, then labeling heuristics)"
    elif not cfg.pipeline_path.exists():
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
    """Read the component interfaces, a pipeline.py example, and the labeler brief format."""
    return CONTRACTS


@server.prompt(name="map", description="Map imagery with DIRA, starting without labels")
def map_prompt(imagery: str) -> str:
    return f"Map {imagery} with DIRA.\n\n{INSTRUCTIONS}"


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
