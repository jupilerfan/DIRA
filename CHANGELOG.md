# Changelog

All notable changes to DIRA are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- DIRA lays no grid over the imagery (#47). Labels, picks, tasks and memory records name WGS84
  places (`lon`, `lat`) instead of unit ids, and `Pick(lon, lat)` replaces `Pick(location)`.
  A `Dataset` needs only its bands, a region (`crs`, `bounds`) and `read`; it may be of any
  size.
- The side of the labeled square is a run setting, `Pipeline.unit_m`, not a `Dataset` attribute
  (#64), so datasets of different resolutions share one square. Without it, the square is the
  encoder's map pixel (`Layout.pixel_m`); a pipeline without an encoder must give it. The `read`
  description states the square once, and `check` reports it under `pipeline`.
  The example `RasterDataset` reads at least one pixel, so a dataset coarser than the square
  still reads.
- The `read` tool has no width cap: every image asks the dataset for 448 px a side, so wide
  views come from overviews. `min_zoom` is gone.
- DIRA looks for imagery only at the places it uses, with one small read (`has_data`); the
  validity mask over every unit is gone.
- The encoder sets the map's pixels: `Encoder.layout` (a `dira.Layout`) and
  `encode(row0, col0, rows, cols)` replace `encode_all` and `encode_box`. An optional
  `windows(iteration, rng)` chooses the windows an iteration maps, every window by default; each
  window's features are kept in the run. `dira export --full` maps every window.
- Samplers see the iteration's map row for row (`ctx.places`, `ctx.predicted_probs`,
  `ctx.features`), with `open_rows` in place of `open_units` and each label's `row`.
- `continue_from` needs the same classes, not the same grid; notes carry over only when both
  runs cover the same region. Runs made before this change are refused.

### Removed

- Tiled datasets (`tiled`, `tile_m`, `tile_ids` and the other tile methods), `[project]
  max_tiles` and `cache_gb`, the tile ranking, `dira.grid`, `dira.tilerank`, `dira.tilestore`,
  and the example tiled dataset. Read many files as one image through a GDAL VRT or a dataset
  that picks the files a read needs.

### Added

- `[labeler] capabilities` in config.toml (set by `setup(labeler_capabilities=...)`
  or `dira setup --labeler-capabilities`) chooses what labelers may do beyond reading and
  labeling: `web` (the CLI's web search and fetch), `memory` (`read_memory`, and the count of
  notes in view captions) and `notes` (`write_memory`). All three are on by default. A
  capability that is off leaves its tool off the tool server and its rule out of the prompt.
  `Job.web` turns each CLI's web tools on or off.
- `[sampler] capabilities` (`--sampler-capabilities`) does the same for a sampler's `ask` jobs,
  which have no DIRA tools: `web` or nothing, `web` by default. `SampleContext.capabilities`
  lists it, and the example judge says it may search the web only when it can.
- `dira.samplers.Sites(points)`: a sampler that labels given WGS84 points, a batch per
  iteration, and skips places that already have a label, also ones from `continue_from`.
  `check` reports how many sites lie in the region with imagery and warns when the caps leave
  some unlabeled.
- `Pipeline.encoder` and `Pipeline.trainer` are optional, as a pair: a pipeline with neither
  only labels. Its run skips `train`, makes no map and writes no `map.tif`, and the samplers get
  `first` every iteration.
- A run stops when its samplers return no pick and no task is open.
- A trial ignores the big run's `[advanced]` `batch_size`, `workers`, `n_max` and `max_iters`,
  so only its own `iters` and `labelers` size it.
- `dira.Annotator`: what a labeler is asked to make of its task (`instructions`), the schema
  of its answer (`schema`) and the label rows its answer gives (`ingest`, at least one).
  `Pipeline.annotator` chooses one; the default, `dira.Classify`, labels one class per unit as
  before. `check` reports it.
- `examples/pipelines/sites.py`: one GeoTIFF labeled only at the sites in `[project] sites`.

### Changed

- The labeler prompt opens with "Correctly annotate one task", gives the annotator's
  instructions in a "What to answer" section, and speaks of a map only when the pipeline
  makes one.
- DIRA assigns each labeler job its task before the job starts, and the prompt shows it under
  "# Your task". `claim_task` is gone, and so are the open-task list in the briefing, the
  preference order and the `unclaimed` count in the label summary. A region task's labeler
  places its site with the new `pin(x, y)`, which only region-task jobs get.
- The stop check runs in the loop after training, and the samplers run only when the run goes
  on. `sample` no longer returns `stop` and `reason`; the loop's result has them under `stop`,
  and a stopping iteration writes `stop.json` but no `next.json`. `iterations_done` counts
  iterations with a `next.json` or a `stop.json` that stopped the run.
- One task kind: every task is a label task at a unit or in a region, with an optional `hint`.
  `review`, `explore`, `review_mistake`, defend and correct are gone. A labeled unit can be picked
  again; its labeler sees the earlier labels, and the newest label wins (older labels stay in
  labels.parquet as `dropped`).
- `Pick(location, path, hint)`: `meta` is gone. The samplers choose the first batch too: each
  sampler's `first(ctx, n)` runs before any map (random units with imagery by default). The seed
  step, `seeds = True` and `judge = True` are gone.
- The judge is no longer part of DIRA (`dira.judge`, `JUDGE.md`, `iters_per_epoch`,
  `judge_model`, `n_panels` are gone); it is an example sampler that calls the new
  `ctx.ask(prompt, schema, image)`, which runs one agent job for any sampler.
- The train step fits the Trainer and predicts the map, nothing more: no cross-validation, no
  out-of-fold mistakes (`oof.parquet`), no despeckle. Its summary is `train.json`.
- The stop rule reads how much of the map changed: under `eps` (1%) of the units, three
  iterations in a row, or a cap.
- Copilot runs as `copilot -p` only, like Claude Code and Codex: the ACP session pool and its
  process restarts are gone. A Copilot job pays the CLI's start again, about 8 s. Every CLI reaches the labelers' tools on the run's HTTP server; the
  stdio tool server is gone.
- DIRA keeps no model prices: the price table, the cost estimate and `budget_usd` are gone.
  `status` and the report show tokens, and the dollar cost a CLI reports.
- `Pipeline.subclasses`, sow's date keys (`iso_time`), the model bundle (`save_bundle`,
  `load_bundle`, `predict_tiles`) and `Dataset.attach` left DIRA; the bundle and sow dates live
  in a separate web client.
- `dira export` before any map writes the labels, report and diagnostics instead of failing.
  `status`'s `latest` is the last finished iteration, so it updates after the sample step.

### Added

- The assistant designs the loop with the user, part by part, and writes every part in
  `dira/pipeline.py`. `check` names the part that failed (`failed`) and those only a live run
  tests (`untested`).
- `run(trial=true)`: a new small run of the same pipeline.py, `<name>-trial`, of 2 or more
  iterations (the samplers act only between iterations), 2 labelers by default, another model or
  effort if asked, the judge every iteration. The big run starts with no labels of its own.
- `status` follows the run started last and returns one `state` (not_started, running, done,
  stopped, failed, crashed) and the `latest` iteration with its own cost. A run whose worker
  died without an end mark is `crashed`.
- `setup(effort=...)`; `[advanced]` refuses a key DIRA does not know. `setup` checks every
  value (runner, effort, labelers, iterations, sizes, distinct class names) before it saves
  anything, the brief included.
- `dira.IO_LOCK` is reentrant, so a dataset's own `read` may hold it as the contracts say; DIRA
  holds it around every read, and a plain lock deadlocked `check` on the first such dataset.
- `Dataset.site_only`: a dataset labelers read only at their own site, such as last year's
  label map.
- Labelers and the judge can search and fetch the web through their CLI (Claude Code, Codex,
  Copilot CLI), on by default; `[ablation] web = false` turns it off. Runs created before this
  stay off the web.
- `read(lon=, lat=)` reads any dataset at another place, the same way as at the site, e.g. to
  compare with a place whose class is known; `[ablation] at = false` turns it off. Runs created
  before this read only at their site.
- Views for every labeler with tools, not only explore holders: `claim_task` gives the task's
  site (lon, lat) and its view path, the smallest quadtree view around the site. `read(path=)`
  alone moves the labeler to that view and shows it, of any dataset (`dataset`), the site outlined;
  `read(path=, x=, y=)` reads the spot `x`, `y` percent into that view, converted to lon and lat.
  `read` with no place fails. `dira.quadtree.lonlat_at` and `unit_at` turn a spot of a view into
  lon and lat or a unit; `claim_task(x=, y=)` pins an explore task with the same step, in the
  latest view or else the task's own.
- `[ablation] abstain = false`: labelers cannot answer unknown; the prompt asks for a class and
  the answer schema allows only the class (and subclass) names.
- A sampler with `seeds = True` fills the first batch instead of the random seed sites, e.g. a
  fixed list of sites.
- `read` refuses the options the run's `[ablation]` withholds (`bands` or `expression` with
  `bands = false`, `period` or `stat` with `timeseries = false`) with a message naming them,
  instead of dropping them silently and answering in true color or at one date.
- `check` tests the samplers on every unit with imagery, not the first four tiles, so a sampler
  that picks fixed units anywhere on the grid passes.
- Prices of Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, GPT-6.1 Sol and GPT-6 Luna; `PRICE_DATE`
  2026-10-19.

### Removed

- The MCP keeps only what the loop needs. The `[ablation]` section is gone with every switch:
  each labeler always gets `read` with zoom, bands, dates and other places, the memory with notes
  and history, and `review_mistake`; agents always search the web; labelers may always answer
  unknown. The fixed-image labeler without tools, `[project] seed_from` and held-out tiles are
  gone; DIRA reads no `[ablation]` section. Research experiments run on a fork that
  keeps the switches.
- DIRA no longer reads old runs, configs or pipeline.py files: cell and block keys, the one
  `image` key, old task kinds, runs without `probs.npy` or a config snapshot, `case.py`,
  `Pipeline(sampler=...)`, the old `pick(ctx, candidates, n)` signature and imports of moved
  parts all fail as Python reports them.
- `Project.edit_labels` and `label.USER_JOB` moved to a separate web client; the loop still writes its labels
  under `Project.labels_lock`, so a client that takes the lock can edit them during a run. A
  label any client sets during an iteration still outranks a labeler's at the same unit.
- DIRA ships no Dataset, Encoder, Trainer or Sampler. `RasterDataset`, `TiledDataset`,
  `FolderTiles`, the Sentinel and Landsat sources, `PixelStatsEncoder`, `StackEncoder`,
  `SubprocessEncoder`, `RandomForestTrainer` and the judge, mistake, uncertainty and diversity
  samplers moved to `examples/` as code to read or copy; nothing installs them, and
  `Pipeline.samplers` has no default. A judging sampler sets `judge = True` and calls
  `dira.judge`. The pipeline.py template, `dira demo`, `python -m dira.predict` and the COG copy
  that `setup` prepared are gone. A pipeline.py that imports a moved class must change its
  imports.
- `setup` keeps the run settings only: `dataset`, `encoder`, `trainer` and `remember` are gone,
  and `description`, `times`, `bands`, `iters_per_epoch` and `colors` live in config.toml (the
  CLI options still save them). `image` is `imagery`, a list of files, folders or patterns; an
  old `image` key still reads. `inspect(paths)` reports facts about the files and no suggestion.
- `Pipeline.practice`, `dira.Practice` and the labelers' `practice` tools are gone; an old
  `[ablation] practice` key is ignored.
- No view and no `read` image shows the map any more, and a pinned explore task's line no longer
  carries the map's class and uncertainty: labelers see imagery only. The judge still scores
  views with the map beside them. `Explorer.beside` and `spatial.map_window` are gone.
- `setup(brief=infer|research)` and the CLI's `--brief` are gone: `dira/BRIEF.md`, if present, is
  what every labeler reads first, in any form; `brief_text` still saves it.

### Changed

- DIRA supports Python 3.14 as well as 3.12 and 3.13.
- The `read` description lists every dataset the same way, the default marked: its band
  meanings, its dates (or "One image, no dates."), whether it reads only at the site, and its
  square and buffer limit. The parameter lines no longer describe the default alone. `period`
  and `stat` stay in the tool when any dataset has dates, not only the first, and fail on a
  dataset without them.
- The `read` description says how an image of several dates looks: one 448 px square per date,
  all in one image that grows with every date.
- The server instructions give the goal and pointers, not a script, and speak of imagery, not
  one GeoTIFF. The assistant tells the user its design for each part and waits for a yes before
  it writes pipeline.py. Tiled datasets moved to `dira://contracts/more`. `Encoder`, `Trainer`
  and `Sampler` are abstract classes like `Dataset`, each with its one method abstract, and every
  part inherits its class; the contract's section for each comes from its class's docstring.
  `dira.Model` is gone, and no contract is a `typing.Protocol`. The Dataset contract has the
  tile hooks the loop calls on a tiled dataset (`tile_ids`, `full_tiles`, `refresh`, `version`,
  `prefetch`, `grid_spec`, `attach`), with defaults for a grid whose every tile is there from the start;
  `tile_ids()` lists the tiles that can be read now, and every other tile method follows it.
  On a tiled dataset `valid` and
  `unit_xy` are lookups that read tile by tile, never arrays over the whole grid, and the
  default `version` asks a tiled dataset to say what a box reads. A tiled run pins its grid
  (`[project] grid`) when it is created. A model bundle pickles the encoder with the pipeline's
  datasets, and names a missing source for the map's own imagery.
- A run cannot start while another run of the project is live, a trial deletes the last trial
  only once it can start, and a resumed worker clears the earlier end marks. A pipeline.py that
  imports a part DIRA no longer ships says where it went.
- A capped tiled run (`[project] max_tiles`) picks its tiles by the last map's class entropy:
  until the cap each iteration adds new tiles, then the 10% of mapped tiles whose map is least
  mixed (entropy over every class) give way to tiles never mapped, at least one. A tile that
  leaves does not come back, and tiles holding labels no longer keep their seat. Each tiled map
  writes `tile_classes.json`, its units per class per tile. The embedding-signature ranker and
  `TiledDataset.signatures()` are gone.
- Tiles replace cells: one image is cut into a grid of tiles (`tile_m`, the CLI's `--tile-m`;
  `inspect` reports `tile_m`, `tile_units`, `n_tiles`), and a folder of tiles uses its files.
  Cross-validation holds out whole tiles (one tile: in-sample, flagged degenerate as before),
  the first batch puts one site in each of `batch_size` random tiles, judge panels sit in
  distinct tiles, and `[ablation] holdout_tiles` names tile ids (`r{row}c{col}` on one image).
  `seed_cells` and `new_cells_per_iter` are gone. Datasets give `n_tiles`, `tile_units`,
  `tile_ids()`, `tile_of(units)` and `units_of_tiles(tiles)`; a site's meta names its `tile`.
  Old keys in config.toml (rewritten on the next save), pipeline.py, and saved runs still load
  under the new names, and a saved holdout of cell numbers reads as the tiles at those places;
  memory records drop their old cell number. A tiled run caches features per tile under
  `cache/tiles/`, so it encodes again once, and `dira check` on tiles encodes one 32-unit box.
  `encode_block` is `encode_box`, `block()` is `box()`, and `PixelStatsEncoder(block_units=)`
  is `chunk_units=`.
- Time is dates, never step numbers. A stack's `times` are ISO dates or intervals of dates
  (sow's window keys `YYYY_bwNN`, `YYYY_mMM` and `YYYY_dDDD` read as their dates; other labels
  are an error), `read` takes `period` as dates and ranges (`"2025-07-20"`,
  `"2025-06-01/2025-08-31"`), and tables, captions and `stat = "peak"` or `"trough"` report
  dates.
- Every `read` call names its place with `lon` and `lat`; `read` no longer reads at a bound
  site without them. A job's allow list (`read.Places`) takes its site and, with
  `[ablation] at`, any other point. Claims, pins and defended reviews give the new
  location's coordinates.
- Mistake review never deletes a label. `review_mistake` takes `correct` or `defend` (was `drop`
  or `defend`): a correction's answer replaces the label, and an unknown or unchanged answer keeps
  it. A defended review no longer labels a feature-space lookalike of the model's class; its job
  labels the fill sampler's next unlabeled site (the uncertainty sampler by default). The label
  summary reports `corrected` and `refilled` instead of `dropped` and `lookalikes`.
- `Dataset.window(unit, width_m, times)` is now `Dataset.read(lon, lat, width_m, times)`, a read
  around a WGS84 point, and `default_times` and `quality` take `(lon, lat)`. Only the pipeline's
  own imagery declares a grid; a secondary dataset declares `description`, `bands` and `unit_m`
  and reads at the point, so it no longer has to share the primary grid.
- `check` reports `read_s` instead of `window_s`.
- The `Dataset` contract is smaller. `read(lon, lat, width_m, bands=None, times=None, px=None)`
  takes the bands to return and an output size; the judge's and explore views use it, so
  `region` is gone. The map's dataset declares `crs` and `bounds` (west, south, east, north) and
  optionally `cell_m`; DIRA lays out the grid and finds the units with imagery, so `side`,
  `cells_side`, `unit_transform` and `valid` are no longer declared. `default_times` and
  `quality` are gone: a read without `period` returns every time step, images included, and
  the table has no `valid` or `scenes` columns.
- The `read` tool's `type` is now `dataset`, and `at=[lat, lon]` is now `lon=` and `lat=`. Every
  point DIRA writes is longitude first, task lines included.
- `check` reports `view_s` instead of `region_s`.
- The `Sampler` contract is smaller. `pick(ctx, n)` returns `Pick`s best first, and DIRA keeps
  the first `n` it can use, so `candidates` is gone. A `Pick` is a `location` (a unit id) or a
  `path`, plus `meta`; `hint` moved into `meta`, and `meta["review"]` asks for a review. `ctx`
  holds `predicted_probs`, `features`, `rng`, `labels` and `project`; `map_class`,
  `uncertainty`, `unit_xy`, `min_sep_m` and `queued` are gone, and `UncertaintySampler` and
  `DiversitySampler` take `min_sep_m`. A sampler's old `pick(ctx, candidates, n)` fails with the
  fix. Each iteration saves `probs.npy`.
- Tasks name the sampler that posted them, and `kind` is gone: a task is `label`, `review` or
  `explore`, read off the pick. Memory logs from older runs read in the new names. `next.json`
  reports `n_reviews`, `new_sites`, `new_by_class` and `tasks` by sampler.

## [0.1.0] - Unreleased

First public release.

### Added

- MCP server (`dira serve`) with six tools: `inspect`, `setup`, `run`, `status`, `check`, and
  `stop`. It works in Claude Code, GitHub Copilot CLI, and Codex.
- The mapping loop: VLM labelers label units in parallel, a random forest learns a map from their
  labels, and the judge, mistake, and uncertainty samplers pick where to label next. No starting
  labels are needed.
- Datasets: one GeoTIFF, multi-date stacks, the built-in Sentinel-2, Sentinel-1, and Landsat
  sources, and tiled areas too large for one file.
- Outputs: the labels, the class map as a COG, a diagnostics report, and a model bundle that
  `python -m dira.predict` applies to new tiles.
- `dira/pipeline.py` to replace the dataset, encoder, trainer, or samplers.
