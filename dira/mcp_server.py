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
locations through your coding CLI. A random forest learns from those labels, and samplers pick
where to label next: labels the model disputes, regions a judge flags on the map, and the least
certain units.

Project state is stored in ./dira: config.toml, pipeline.py, BRIEF.md, cache/, runs/<name>/, and
out/<name>/. The server provides six tools. The dira://contracts resource explains the Dataset,
Encoder, Trainer, and Sampler interfaces, with a pipeline.py example and the brief format.

Follow these steps in order:

1. Call inspect(image). The result includes image details and these fields: `suggest` for the
   recommended unit size, tile size, grid, labelers, iterations, and `suggest.dataset` when
   the bands match a built-in source (sentinel2, sentinel1, landsat8, ...); `stack` when the
   GeoTIFF is a multi-date stack (its dates and bands); `user_defaults` for the machine's settings;
   `effective` for defaults combined with machine and project settings; `runners` for installed
   CLIs; and `missing` for settings you must ask about.
2. Ask ONE question and get ONE confirmation. Ask for class names and how to brief the labelers.
   With `research`, research the area, season, and ways to tell the classes apart on the web,
   then write dira/BRIEF.md. With `provided`, use text from the user. With `infer`, the default,
   work from the imagery alone. Show the defaults for all other settings: unit size, labelers
   per iteration, iterations, iterations per epoch (the judge sampler reviews the map once per
   epoch; 0 turns it off), runner, models, encoder, trainer, and a one-sentence description of the
   imagery. The unit is the output map's pixel. By default it is one input pixel, so the map
   has the input's resolution; say this in plain words with `suggest.unit_m` and
   `suggest.n_units`, and have the user confirm it. Also state the tile with
   `suggest.tile_m`, `suggest.tile_units`, and `suggest.n_tiles`: the square of units that
   cross-validation holds out whole and the first batch spreads over, at most 32 units wide by
   default. Have the user confirm it or set `tile_m`. A folder of tiles brings its own tiles:
   state `n_tiles` instead. `given` in `unit_source` or `tile_source` means the value comes from
   dira/config.toml. When `stack` is set, say the image has
   `stack.n_times` dates x B bands, name the first and last date, and say labelers read a
   per-date table and can compute indices with `expression`; pass `times` and `bands` to setup
   only to override a wrong detection. When `suggest.dataset` is set, say which source the
   bands match and that its class names the bands, converts values to physical units
   (reflectance 0 to 1, backscatter in dB, temperature in kelvin) and picks the true color;
   pass `dataset=` to setup unless the user objects. With `suggest.dataset_candidates`, ask
   which platform it is. Change the other defaults only
   if the user objects. Offer `remember` if the runner or models differ from the machine
   defaults.
3. Call setup(...) with the confirmed values. It saves dira/config.toml and creates
   dira/pipeline.py from the dataset class, keeping that file if it already exists. Passing
   brief_text also writes dira/BRIEF.md. When needed, setup prepares a tiled GeoTIFF with
   lower-resolution previews (overviews) in dira/cache. With brief=research, write
   dira/BRIEF.md before continuing. Use the format in dira://contracts.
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
from dira import (JudgeSampler, MistakeSampler, Pipeline, PixelStatsEncoder, RandomForestTrainer,
                  RasterDataset, UncertaintySampler)


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(cfg.image, unit_m=p.get("unit_m"), tile_m=p.get("tile_m"),
                         times=p.get("times"), bands=p.get("bands"),
                         description=p.get("description", ""), stretch=p.get("stretch", "auto"),
                         cache_dir=cfg.cache_dir)
    return Pipeline(name=cfg.name, classes=list(p["classes"]), colors=list(p.get("colors", [])),
                datasets=[data], encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir),
                trainer=RandomForestTrainer(),
                samplers=[JudgeSampler(), MistakeSampler(), UncertaintySampler()])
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

The built-in `dira.RasterDataset` reads one GeoTIFF, static or a time-major stack: T time
steps x B bands, plane `t * B + b + 1`. It takes `bounds` from the file. It detects a stack
from the JSON tags `times` (or `biweeks`) and `bands`, or from band descriptions named
`"{time}_{band}"` where the same B band suffixes repeat for each time; `times=` and `bands=`
override that. Each time must be an ISO date or interval of dates; sow's window keys
(`2025_bw13`, `2025_m07`, `2025_d196`) read as their dates. Override `plane_index(t, b)`
for another plane order and `planes(arr)` to scale raw values. `PixelStatsEncoder` uses every
plane, so a stack's features hold the whole series. A Sentinel-2 stack quantized to uint8
(reflectance `(q - 1) / 254`, 0 for no data) needs only `planes`; build it in place of
`dira.Sentinel2`:

```python
class S2Stack(dira.Sentinel2):
    def planes(self, arr):
        out = (arr.astype(np.float32) - 1.0) / 254
        out[arr == 0] = np.nan
        return out
```

The built-in sources `dira.Sentinel2`, `Sentinel1`, `Landsat8`, `Landsat9`, `Landsat7`,
`Landsat5` and `Landsat4` subclass `RasterDataset` and only declare class attributes:
`all_bands` (canonical band -> description), `aliases` (a file's band description -> canonical
band), `true_color`, `stretch`, `scale` and `offset` (per band or for all; `planes()` returns
`raw * scale + offset`), `nodata` and `blurb`. `[project] dataset` selects one; `inspect`
suggests it from the band descriptions. Declare your own the same way in pipeline.py, and
override `planes(arr)` only for a non-linear encoding.

If you read rasters without these helpers, hold `dira.IO_LOCK` during each read. MCP tool calls
run on threads, and GDAL handles are not thread-safe.

### Tiled datasets

For areas too large for one GeoTIFF, `dira.TiledDataset` reads tiles on one pixel lattice
(`tiles/{id}/<key>.tif`; subclass it with a source, `class S2Tiles(TiledDataset, Sentinel2)`,
to decode that source's bands) through a tile source: `dira.FolderTiles(folder or pattern
with {id})`, or any
object with `tiles()` and `fetch(tile_id) -> local path`. One global unit grid covers every
planned tile; `grid=` (the `grid_spec()` saved in `[project] grid`) pins it, so unit ids never
move. Its tiles are the files: `tile_ids()` lists the arrived ones and `tile_of(units)` names the
first that holds each unit. No array over every unit exists: `valid` and `unit_xy` are computed
per unit on demand, and `units_of_tiles(tiles)` lists the valid units of whole tiles. Each
iteration maps whole tiles, its domain: every arrived tile, or with
`[project] max_tiles = N` at most N of them: new tiles until the cap, then each iteration the
10% of mapped tiles with the lowest class entropy in the last map give way to tiles never mapped.
A tile that arrives mid-iteration joins at the next map. The samplers and the
judge's views pick from the domain, and the export writes one COG per tile under
`out/<name>/tiles/`; large-scale inference maps the rest.

On a tiled dataset the encoder implements, besides or instead of `encode_all`:

- `encode_box(row0, col0, rows, cols) -> (rows * cols, d) float32`: the features of a box of
  units (row-major), computed from the box alone plus whatever margin it reads itself. A
  dataset's `box(row0, col0, rows, cols)` returns every plane of a box as
  `(planes, rows * unit_px, cols * unit_px)` float32 with NaN off the imagery.
- `version(row0, col0, rows, cols) -> str`: changes whenever those features would, e.g.
  `f"my-encoder-v1|{dataset.version(row0 - 1, col0 - 1, rows + 2, cols + 2)}"`, the dataset's
  version of what the box and a one-unit margin read (tile ids and their versions).

Features are cached per tile under `cache/tiles/`, keyed by `version`. The same encoder object
runs on a cluster node for large-scale inference: it must not rely on files outside the map's
folder, and must pickle (keep open handles out of its state). `dira.PixelStatsEncoder` and
`dira.StackEncoder([...])` (features of several encoders side by side) do both.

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
the batch slots that remain. The default is `[JudgeSampler(), MistakeSampler(),
UncertaintySampler()]`:

- `dira.JudgeSampler` runs on the iteration that closes an epoch (`[project] iters_per_epoch`,
  default `min(max_iters, 3)`; 0 turns it off). A sub-agent using `[runner] judge_model` scores
  `n_panels` paired imagery-and-map views from 1 to 10, writes judge.json, saves its findings to
  memory, and posts up to three areas whose hint says which class to look for and how.
- `dira.MistakeSampler` posts a review at each labeled unit whose label the cross-validated
  model disputes with high confidence, the most confident first, up to
  `[advanced] similarity_uncertainty_split` of the batch. The reviewer either corrects the label
  (its answer replaces it; an unknown answer keeps it) or defends it (the label stays and the
  reviewer labels the last sampler's next unlabeled site instead). `[ablation] mistakes = false`
  turns it off.
- `dira.UncertaintySampler(min_sep_m=None)` fills the remaining slots with the least certain
  units of each predicted class, `min_sep_m` apart (None: `[advanced] min_sep_m`).
  `dira.DiversitySampler()` instead takes the unit nearest each cluster centre of the open units'
  features.

Replace the last entry to change how the batch is filled (`sampler=` does the same), drop an
entry to remove that mechanism, or add your own sampler anywhere in the list.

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
JOB_USD = {"gpt-6-astra": (0.17, 0.40)}  # (labeler job, judge job): typical cost, varies by image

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

    Suggest a unit size (one input pixel), tile size, grid, labeler count, iteration count, and
    the built-in dataset the bands match. Also return settings saved in dira/config.toml, machine
    defaults, and installed coding CLIs.
    Always call this first.
    """
    cfg = config.load(home())
    path = Path(image).expanduser()
    if not path.is_absolute():
        path = (home().parent / path).resolve()
    from dira import tiles

    is_tiled = tiles.tiled(path)
    if not path.exists() and not is_tiled:
        raise ToolError(f"{path} does not exist")
    try:
        if is_tiled:  # tiles: a folder, or a pattern like tiles/{id}/<key>.tif
            facts = tiles.inspect(path, cfg.project.get("unit_m"))
        else:
            facts = raster.inspect(path, cfg.project.get("unit_m"), cfg.project.get("tile_m"))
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
    tile_m: float | None = None,  # None: automatic; a folder of tiles brings its own
    times: list[str] | None = None,  # None: detect a multi-date stack from the GeoTIFF
    bands: list[str] | None = None,  # None: band names from the GeoTIFF
    dataset: str | None = None,  # None: RasterDataset; else a built-in source from inspect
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

    Create dira/pipeline.py from built-in components, but keep it if it already exists. If the image
    lacks tiles or overviews, prepare a GeoTIFF with both in dira/cache. `unit_m` is the map pixel
    and `tile_m` the tile cross-validation holds out whole, both in meters. `times` and `bands` name
    the dates and bands of a multi-date stack when detection gets them wrong. `dataset` names a
    built-in source from inspect's `suggest.dataset` (sentinel2, sentinel1, landsat8, landsat9,
    landsat7, landsat5, landsat4): pipeline.py then builds that class, with named bands, physical
    units and true color. `iters_per_epoch` is how often the judge reviews the map (default
    min(max_iters, 3); 0 never). Set `brief` to infer, provided, or research. Pass `brief_text` to
    write dira/BRIEF.md. Set `remember` to save the runner and models as machine-wide defaults.
    Return the grid details, loop constants, and a cost estimate.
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
        "tile_m": tile_m,
        "times": times,
        "bands": bands,
        "dataset": dataset,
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
    try:
        pipelinefile.render(will)  # every template input is valid before anything is saved
    except (KeyError, ValueError) as exc:
        raise ToolError(f"cannot build pipeline.py: {exc}") from exc
    if runctl.locked(will.run_root):
        raise ToolError(f"run '{will.name}' is live: stop() before changing its setup")
    config.save(h, project=project, runner=run)
    cfg = config.load(h)
    if remember:  # the resolved choice, so the machine defaults never hold an empty table
        config.save(config.USER_PATH.parent, runner=dict(cfg["runner"]))
    from dira.tiles import tiled

    is_tiled = tiled(cfg.image)
    if not cfg.image.exists() and not is_tiled:
        raise ToolError(f"{cfg.image} does not exist")
    t0 = time.time()
    prepared = cfg.image if is_tiled else raster.prepare(cfg.image, cfg.cache_dir)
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
            "n_tiles": ds.n_tiles,
        }
        if ds.tiled:  # the grid never moves once a run exists: pin it
            grid["tiled"] = True
            if not cfg.project.get("grid"):
                config.save(h, project={"grid": ds.grid_spec()})  # ty: ignore[unresolved-attribute]
        else:
            grid["tile_m"] = float(ds.tile_units * ds.unit_m)
            grid["valid_share"] = 1.0 if ds.valid is None else round(float(ds.valid.mean()), 3)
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
