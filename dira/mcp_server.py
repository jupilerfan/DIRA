# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from inspect import cleandoc

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dira import Dataset, Encoder, Sampler, Trainer, config, runctl
from dira import check as _check

INSTRUCTIONS = """\
DIRA turns satellite imagery into a map without starting labels. Its loop has five parts:
one or more Datasets read the imagery, Labelers (agents on a coding CLI) label the tasks, an
Encoder turns imagery into features, a Trainer learns a map from the labels, and Samplers
pick where to label next. You write all but the Labelers in dira/pipeline.py.

Help the user design a good loop for their mapping task, then write it and test it with them.
Propose a simple design that works well, and add to it when a trial shows a need.
A run trains on few labels (labelers x iterations, often tens to a few hundred) and maps the
encoder's pixels. A labeled square can be as small as one input pixel: labelers see it outlined
inside a view of any width. The imagery can come as one file or many: by band, by date, by tile,
or any other split; the Dataset reads it at any WGS84 place, and DIRA lays no grid over it.
Before you write pipeline.py, tell the user your design in plain words, a line or two for each
part: how the Dataset reads the imagery, which features the Encoder computes and why, the
Trainer, and what each Sampler picks. Wait for the user's yes or changes. Ask again before you
change a part. contracts() says what each part must provide.
Every pick gets one of the classes, with no unknown: unless the classes cover every place in
the region, add a catch-all class such as "other".
Offer to write dira/BRIEF.md with the user: what the labelers should know about the area and
how to tell the classes apart, researched on the web if they want.

Pointers:
- inspect(paths) gives facts about the files and the installed CLIs.
- contracts() gives the interfaces and a pipeline.py example; contracts(more=true) covers large
  regions. The same text is in the dira://contracts and dira://contracts/more resources.
- setup(...) saves the run settings.
- check() tests the parts in pipeline.py. Labelers need a live run.
- run(trial=true) runs a small loop of 2 or more iterations. The user picks its size.
- After a trial that works and a yes from the user, run() starts the big run.
- status(wait=true) reports each iteration: the labels, how much of the map changed, and the
  tokens used. Map change is not map accuracy.

Never label, train or judge the map yourself. Never look for ground truth.
"""


def section(cls: type) -> str:
    name = cls.__name__
    return f"## {name} (`dira.{name}`, abstract)\n\n{cleandoc(cls.__doc__ or '')}\n"


SKELETON = """\
# DIRA interface reference

Define `build(cfg) -> dira.Pipeline` in `dira/pipeline.py`. DIRA ships the interfaces below and
no implementation of them: write each part for the task. Labelers label with two tools, `read`
and `draw`: a point or a polygon with one of the classes, saved in the run's labels.parquet.
To only label and make no map, leave out the encoder and the trainer.
`cfg` is a `dira.config.Config`:
`cfg["project"]` is the `[project]` section of `dira/config.toml`, `cfg.imagery` the saved
imagery paths (files, folders or patterns), `cfg.image` the first of them, `cfg.name` the run
name, and `cfg.cache_dir` a folder for caches.

Install any packages your pipeline imports in the environment that runs `dira serve`. The
detached run and its labelers' tool server use that same Python interpreter.

```python
import dira


class MyDataset(dira.Dataset):
    \"\"\"How the imagery is read.\"\"\"
    def read(self, box, bands=None, dates=None, *, width=None, height=None): ...


class MyEncoder(dira.Encoder):
    \"\"\"The map's pixels and what describes each.\"\"\"
    layout = dira.Layout.over(crs, bounds, pixel_m)   # the map's pixels
    def encode(self, row0, col0, rows, cols): ...     # (rows * cols, d) float32


class MyTrainer(dira.Trainer):
    \"\"\"What learns the map.\"\"\"
    def fit(self, labels, encoder): ... # a model with predict_proba(F)


class MySampler(dira.Sampler):
    \"\"\"Where to label next.\"\"\"
    def pick(self, ctx, n): ...         # dira.Pick items, best first


def build(cfg) -> dira.Pipeline:
    p = cfg["project"]
    data = MyDataset(...)
    # unit_m: the side of the square a labeler labels, in every dataset; None: the encoder's
    # map pixel (required without an encoder)
    # cfg.region: the saved Box, with bounds in its own projected, meter-based CRS
    return dira.Pipeline(name=cfg.name, classes=list(p["classes"]), datasets=[data],
                         encoder=MyEncoder(), trainer=MyTrainer(), samplers=[MySampler()],
                         unit_m=p.get("unit_m"), region=cfg.region)
```

"""
BRIEF_AND_MORE = """\
## Brief

`dira/BRIEF.md`, if present, is what every labeler reads first. Keep it under a page.

## More

contracts(more=true) covers large regions: wide views, and maps of many pixels.
"""
CONTRACTS = "\n".join(
    [SKELETON, *map(section, (Dataset, Encoder, Trainer, Sampler)), BRIEF_AND_MORE]
)
MORE = """\
# DIRA interface reference: more

## Large regions

DIRA reads no imagery up front. Imagery is checked only at the
places DIRA uses, with one small read each. A Dataset of any size works the same way.
When overviews are available, read the level suited to the requested ground resolution.
Labeler views keep their aspect ratio
without square padding; agents zoom in pixels of their current view. Many files read as
one image through a GDAL VRT, or through a Dataset that picks the files a read needs.

The map has the encoder's pixels (`Encoder.layout`). An iteration encodes and predicts the
windows the encoder's `windows(iteration, rng)` returns, every window of the layout by default
(256 x 256 pixels each, `layout.windows()`), but only those that hold part of the run's region,
and only the pixels inside it. Each window is encoded once per run and kept under
the run's `features/`. To keep iterations fast on a map of many pixels, return fewer windows,
e.g. a fresh random set each iteration: samplers pick from what an iteration mapped.
`dira export --full` maps the whole region with an iteration's model.
"""
server = MCPServer("dira", instructions=INSTRUCTIONS)


@server.tool()
def inspect(paths: list[str]) -> dict:
    """Read facts about imagery files and Zarr stores: size, bands and their descriptions, the
    dimensions an array spreads over its bands (such as time), data type, coordinate system,
    resolution, bounds and tags. Dimensions with more than 12 values report their count and the
    first and last three values. Each path is a file, a Zarr store, a folder or a pattern such as
    tiles/*/s2.tif; a store of several arrays lists their GDAL names, each described. Also return
    the saved settings, the installed coding CLIs, and the settings still missing. Call this
    first."""
    from dira import facts
    from dira.agents import runners

    h = config.home()
    cfg = config.load(h)
    out = facts.inspect([cfg.path(p) for p in paths])
    if not out["n_files"]:
        raise ToolError(f"no imagery file found under {', '.join(paths)}")
    return out | {
        "saved": {"project": cfg.project, "runner": cfg["runner"], "labeler": cfg["labeler"]},
        "runners": runners.detect(),
        "missing": config.missing(cfg),
        "home": str(h),
    }


@server.tool()
def setup(
    imagery: list[str] | None = None,
    classes: list[str] | None = None,
    name: str | None = None,
    unit_m: float | None = None,
    region: dict | None = None,
    brief_text: str | None = None,
    labelers: int | None = None,
    runner: str | None = None,
    labeler_model: str | None = None,
    effort: str | None = None,
    max_iters: int | None = None,
    labeler_capabilities: list[str] | None = None,
    sampler_capabilities: list[str] | None = None,
) -> dict:
    """Save the run settings to dira/config.toml. Values not given keep their saved value.

    `imagery` lists the files, folders or patterns that the Datasets in dira/pipeline.py read.
    `unit_m` (the side of the square a labeler labels, the same in every dataset) is in meters;
    pipeline.py passes it as `Pipeline(unit_m=...)`, and without it the square is the encoder's
    map pixel. `region` is {"crs": "EPSG:...", "bounds": [west, south, east, north]},
    the area to label and map, required on the first setup. Its CRS must be projected in meters;
    inspect reports each file's crs and bounds. pipeline.py passes cfg.region as
    `Pipeline(region=cfg.region)`. `labelers` is the number of
    Labelers for each iteration. `labeler_capabilities` lists what labelers may do beyond reading
    and labeling: "web" (search and fetch), by default; none with []. `sampler_capabilities`
    lists what a sampler's agent job may do: "web" by default, none with []. `brief_text` saves
    dira/BRIEF.md, the labelers' brief. Other keys of dira/config.toml (colors, a description of
    the imagery) can be edited in the file.
    Return any warnings and the next step. DIRA estimates no cost: look up the model's price
    if the user wants one.
    """
    try:
        return config.setup(
            config.home(),
            imagery=imagery,
            classes=classes,
            name=name,
            unit_m=unit_m,
            region=region,
            brief_text=brief_text,
            labelers=labelers,
            runner=runner,
            labeler_model=labeler_model,
            effort=effort,
            max_iters=max_iters,
            labeler_capabilities=labeler_capabilities,
            sampler_capabilities=sampler_capabilities,
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def check() -> dict:
    """Test the parts in dira/pipeline.py one by one: the Datasets, the Encoder, the Trainer
    with fake labels, and the Samplers. Report the layout, the timings, the first part that
    failed, and the parts only a live run tests."""
    cfg = config.load(config.home())
    if not cfg.pipeline_path.exists():
        raise ToolError("no dira/pipeline.py yet: write it (see contracts()), then check()")
    return _check.check(cfg)


@server.tool()
def run(
    trial: bool = False,
    iters: int | None = None,
    labelers: int | None = None,
    labeler_model: str | None = None,
    effort: str | None = None,
) -> dict:
    """Start or resume a run in a detached process and return at once. Follow it with
    status(wait=true).

    With `trial`, start a new small run of the same pipeline.py, `<name>-trial`: `iters`
    (2 by default, 2 or more), `labelers` (2 by default), and optionally another model or
    effort. A trial labels at most `labelers` places an iteration. Without `trial`, start or resume
    the big run; `iters` caps this start, and the other values are trial only.
    """
    cfg = config.load(config.home())
    if not cfg.pipeline_path.exists():
        raise ToolError("no dira/pipeline.py yet: write it, then check()")
    if not trial and any(v is not None for v in (labelers, labeler_model, effort)):
        raise ToolError("labelers, models and effort of the big run are setup values")
    try:
        if trial:
            cfg = config.trial(cfg, iters, labelers, labeler_model, effort)
            iters = None
        return runctl.start(cfg, iters, fresh=trial)
    except (RuntimeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def status(wait: bool = False, timeout_s: int = 110) -> dict:
    """Return the state of the run started last (the trial or the big run) and its latest
    iteration: labels, how much of the map changed, and the tokens and cost so far.

    With `wait`, return when the next iteration finishes, the run ends, or `timeout_s` passes.
    """
    return runctl.status(config.load(config.home()), wait=wait, timeout_s=float(timeout_s))


@server.tool()
def stop() -> dict:
    """Stop the run started last and keep finished jobs. Return the next step: a stopped trial
    starts over with run(trial=true); run() resumes the big run."""
    return runctl.stop(config.load(config.home()))


@server.tool(name="contracts")
def contracts_tool(more: bool = False) -> str:
    """Return what each part of dira/pipeline.py must provide: the Dataset, Encoder, Trainer and
    Sampler interfaces and a pipeline.py example. With `more`, return how DIRA handles large
    regions: wide views and maps of many pixels. Read this before you write pipeline.py."""
    return MORE if more else CONTRACTS


@server.resource("dira://contracts", mime_type="text/markdown")
def contracts() -> str:
    """Read the component interfaces and a pipeline.py example."""
    return CONTRACTS


@server.resource("dira://contracts/more", mime_type="text/markdown")
def contracts_more() -> str:
    """Read how DIRA handles large regions: wide views and maps of many pixels."""
    return MORE


@server.prompt(name="map", description="Map imagery with DIRA, starting without labels")
def map_prompt(imagery: str) -> str:
    return f"Map {imagery} with DIRA.\n\n{INSTRUCTIONS}"


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
