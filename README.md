# DIRA

![DIRA: over Kariobangi and Dandora in Nairobi, a class map of buildings, vegetation, bare ground and roads laid as a mosaic in honey, black, green and cobalt, with the DIRA wordmark and the Microsoft AI for Good Lab lockup over its darkened left; a light slider line with a drag handle cuts it from the raw aerial view of the Nairobi River valley and Dandora on the right, where a few pins mark labeled buildings and vegetation.](docs/assets/dira-cover.png)
*Dira* is Swahili for compass.

DIRA (Distributed Imagery Reasoning Agents) turns remote sensing imagery into a map by using Vision-language models to create and improve on its own labels. It connects to your coding assistant through the Model Context Protocol (MCP).

DIRA can be used in Copilot CLI, Claude Code, or Codex. It runs `Samplers` to decide where to label: the judge sampler reviews the map and posts search tasks, the mistake sampler flags labels the model disputes, and the uncertainty sampler picks the least certain units. It assigns those tasks in parallel to VLMs for labeling, and fits a `Trainer` model on the labels to create a map that is used to generate feedback and prepare the next iteration of labeling. This process does not require ground-truth data and instead relies on the VLM's reasoning capability and feature-label alignment to generate feedback.

At the end, you get a core set of labels, a map, and a diagnostic report.

## Install

Install DIRA using [uv](https://docs.astral.sh/uv/) and register it in the coding CLI you use:

```console
uv tool install --from git+https://github.com/microsoft/DIRA.git dira-mcp
uv tool upgrade dira-mcp                         # [OPTIONAL] Upgrade
claude mcp add --scope user dira -- dira serve   # Claude Code
copilot mcp add dira -- dira serve               # GitHub Copilot CLI
codex mcp add dira -- dira serve                 # Codex, shared with the ChatGPT app
```

For Coding CLIs that have no `mcp add`, paste this into its MCP configuration:

```json
{ "mcpServers": { "dira": { "command": "dira", "args": ["serve"] } } }
```

## Use

![DIRA workflow: a Seed of random sites starts the loop as the first Tasks. The Dataset serves imagery to the VLM labelers and, through the Encoder, features to the Trainer. Blue arrows show the loop: labelers work the Tasks in parallel, the Trainer learns a Map of classes and uncertainty, and the Samplers read the map and post the next tasks: the judge sampler reviews the map and names what to find, the mistake sampler flags labels the student disputes, and the uncertainty sampler picks the least certain sites.](docs/assets/dira-workflow.svg)

### From imagery to a map

On NAIP aerial imagery of Talbot County, Maryland, VLM labels accumulate on the left while
the predicted land-cover map improves on the right. No starting labels are supplied.

![NAIP mapping from start to finish: an aerial image gains class-colored label markers while the predicted map develops over ten iterations.](docs/assets/dira-labeling.gif)

### Search tasks from the judge sampler

The judge sampler turns map errors into short search tasks. Three parallel labelers zoom into
the imagery and label useful sites. This separate NAIP run replays their recorded navigation and
labels.

![Three parallel labelers follow the judge sampler's tasks, shown in red: find open water, check field interiors, and find bare ground. They zoom into NAIP imagery and return water, low-vegetation, and barren labels.](docs/assets/dira-judge.webp)

*Imagery: USDA NAIP. Tasks are shortened for readability.*

### Map your own image

Ask your coding assistant to map an image:

> Use DIRA to map crop land in @data/site.tif

The assistant follows this workflow:
1. Reads the image details and suggest a loop configuration.
2. Asks you to confirm the classes and how to prepare the labelers.
3. Saves `dira/config.toml`, creates `dira/pipeline.py` for the config, and saves any heuristics you provide.
4. It `run`s to start the loop in the background.
5. It keeps calling `status` until the run finishes, and reports progress after each iteration.

Each iteration updates these files in `dira/out/<name>/`:

| File | Contents |
|---|---|
| `map.tif` | The predicted map. Band 1 contains class codes. Band 2 contains confidence as a percentage. |
| `labels.geojson` | labels with their class, confidence, reason, iteration, job, and `dropped` flag. |
| `report.md` | Iterations showing label counts, F1 and judge scores, spending, followed by class shares. |
| `diagnostics.html` | A diagnostics page to analyze both the produced memory and latency. |

### Project files and defaults

DIRA stores project state in the project's `dira/` folder:

- `config.toml` stores settings.
- `pipeline.py` connects the dataset, encoder, trainer, and samplers.
- `BRIEF.md` holds the labelers' brief, if you use one.
- `JUDGE.md`, if present, is added to the judge's prompt at every review.
- `cache/` holds prepared imagery and cached data.
- `runs/<name>/` holds labels, agent memory, and every job's transcript.
- `out/<name>/` holds the map, labels, report, and diagnostics page.

Machine-wide defaults for the runner and models go in `~/.config/dira/config.toml`:

```toml
[runner]
name = "copilot"            # copilot | claude | codex
labeler_model = "gpt-6-astra"
judge_model = "gpt-6-astra"
```

Set `remember=true` in the `setup` tool, or pass `--remember` to `dira setup`, to save the runner
and models as machine-wide defaults. Starting an existing run resumes it without repeating
finished jobs, with the settings it was created with: to map the same image differently, give
the new run its own `name`.

## Customize DIRA

Edit `dira/pipeline.py` to customize the four components below:

```python
from dira import (JudgeSampler, MistakeSampler, Pipeline, PixelStatsEncoder, RandomForestTrainer,
                  RasterDataset, UncertaintySampler)


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(cfg.image, unit_m=p.get("unit_m"), block_m=p.get("block_m"),
                         cache_dir=cfg.cache_dir)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        datasets=[data],
        encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir),
        trainer=RandomForestTrainer(),
        samplers=[JudgeSampler(), MistakeSampler(), UncertaintySampler()],
    )
```

### Dataset: read the imagery

A `Dataset` declares its bands and the unit size, then implements `read(lon, lat, width_m, bands=None, times=None, px=None)`: a square of imagery around a WGS84 point, only the bands asked for, at the native resolution or `px` pixels per side. Datasets need not share a grid, so a basemap, another period, or another region plug in the same way, and every `read` names its place with `lon` and `lat`: the labeler's site, or with `[ablation] at` any other place. A dataset with `site_only = True` reads only at the site. A pipeline `Practice` (places of another period with known classes) lets an unsure labeler practice on one before it labels its own site. The pipeline's own imagery also declares where the map lies (`crs` and `bounds`); DIRA lays the grid of units and blocks over it and finds the units with imagery. `RasterDataset` does this for one GeoTIFF; subclass `dira.Dataset` for other data.

Built-in sources (`Sentinel2`, `Sentinel1`, `Landsat8`, `Landsat9`, `Landsat7`, `Landsat5`, `Landsat4`) subclass `RasterDataset` and declare only what their bands mean: names, physical units, true color, and stretch. `inspect` suggests one from the band descriptions and `setup(dataset=...)` builds it. See [docs/datasets.md](docs/datasets.md) to use or add one.

For areas too large for one file, `TiledDataset` reads tiles on one pixel lattice (a folder, or a pattern like `tiles/{id}/<key>.tif`, with an optional `grid.geojson` plan of every tile), fetched through a tile source when first read. No array spans every unit: each iteration maps and samples whole tiles, every one that has arrived or at most `[project] max_tiles` of them (new tiles until the cap, then the 10% with the lowest class entropy in the last map give way to tiles never mapped), and a tile arriving mid-run joins at the next map; features are encoded and cached per block (`encode_box`; `[project] cache_gb` caps that cache, dropping the blocks read longest ago, and `keep_maps` keeps only the latest iterations' maps), the export writes one COG per tile, and `python -m dira.predict` maps whole tiles with a saved model bundle, for example on a cluster. Point `[project] image` at the tile folder or pattern (`data/tiles/{id}/s2.tif`) and `setup` writes the tiled pipeline.

### Encoder: turn imagery into features

An `Encoder` provides `encode_all()`, which returns a `float32` array with shape `(n_units, d)`.
Each row describes one unit using `d` features.

The default `PixelStatsEncoder` calculates each band's mean and standard deviation within
each unit. Any encoder that uses PyTorch must run in a separate process through `dira.SubprocessEncoder`.

### Samplers: choose where to label next

A `Sampler` provides `pick(ctx, n)` and returns `dira.Pick`s, best first: a unit to label
(`location`) or an area to search (`path`), with `meta` for the task line (`meta["hint"]` for an
area, `meta["review"]` to review a label). DIRA keeps the first `n` it can use, and each task
names the sampler that posted it. The `ctx` object holds the model's `predicted_probs`, the
`features`, the `labels`, a seeded `rng`, and the whole `project`.

`Pipeline.samplers` runs in order after each training step and defaults to the three built-ins.
`JudgeSampler` runs on the iteration that closes an epoch: a sub-agent scores paired imagery and
map views and posts up to three sub-region tasks with a hint saying what to find.
`MistakeSampler` posts a review at each label the cross-validated model disputes. The reviewer
corrects the label, or defends it and labels the last sampler's next site instead.
`UncertaintySampler` fills the remaining slots with the least certain units in each predicted
class. `DiversitySampler` clusters a sample of the open units in feature space and selects the
unit nearest each cluster centre; put it in place of `UncertaintySampler()` to use it.

### Trainer: learn from the labels

A `Trainer` provides `fit(X, y, w) -> model`. The returned model must provide `predict_proba`.
For example, you can use XGBoost:

```python
import xgboost as xgb


class XGBoostTrainer:
    def fit(self, X, y, w):
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, colsample_bytree=0.3, n_jobs=4)
        clf.fit(X, y, sample_weight=w)
        return clf
```

An epoch is `iters_per_epoch` iterations (default `min(max_iters, 3)`). The judge sampler runs
once at the end of each epoch; the other samplers run after every iteration. Set
`iters_per_epoch = 0` in `[project]` to run without the judge sampler.

Use the `[advanced]` section of `dira/config.toml` to override loop constants such as
`timeout_s`, `effort`, `seed_blocks`, `new_blocks_per_iter`, `min_sep_m`,
`similarity_uncertainty_split`, and `early_stop` (`false` runs to the iteration cap instead of
stopping on a plateau). The first batch opens `seed_blocks` random blocks (default: one per
labeler) and puts one site in each; every later iteration opens `new_blocks_per_iter` more.

For controlled comparisons, `[project] seed_from = "<run directory>"` starts a run from another
finished run's first batch: the donor must map the same image with the same seed, and its
iteration-0 labels are imported as done seed tasks, so this run trains on them instead of labeling
its own first sites. Only the labels move; notes and later drops stay with the donor.

`[project.subclasses]` lets labelers answer a finer name that is stored as one of the classes,
for a catch-all class whose members look nothing alike: `other = ["water", "roads", "trees"]`
puts those names in the prompt instead of `other`, the label is stored as `other`, and
`labels.geojson` keeps the answer.

The `[ablation]` section exists for controlled experiments. Every key defaults to DIRA as
shipped; a run freezes the section it was created with.

| Key | Default | `false` (or a value) means |
|---|---|---|
| `tools` | `true` | Labelers get one fixed image of their site and no tools; the harness assigns the sites. |
| `zoom` | `true` | `read` serves one image size (`image = true`) instead of a `buffer`. |
| `bands` | `true` | `read` serves true color only: no `bands`, no `expression`. |
| `timeseries` | `true` | `read` serves the clearest date only: no `period`, no `stat`. |
| `at` | `true` | `read` reads only at the labeler's site (and an open practice place). |
| `notes` | `true` | No `write_memory`; `read_memory` shows no notes. |
| `history` | `true` | Task lines and records show no earlier labels, reasons, or reviews. |
| `mistakes` | `true` | The mistake sampler posts nothing; `review_mistake` is not offered. |
| `holdout_blocks` | `[]` | Block ids the loop never samples; the map still covers them. |
| `patch_units` | `8` | Half-width, in units, of the fixed image `tools = false` sends. |
| `web` | `true` | No agent, labeler or judge, can search or fetch the web. |
| `practice` | `true` | No `practice` tools, even with a pipeline `Practice`. |

## Security

DIRA runs your coding CLI unattended, many jobs at once, so each job gets only DIRA's own tools,
`read`, `claim_task`, `read_memory` and the others in the tables above, plus the CLI's web
search and page fetch. DIRA's unit server serves its tools, over stdio or over HTTP on
`127.0.0.1` with a token for each job. No job gets a shell or file edits:

| CLI | How |
| --- | --- |
| Claude Code | Built-in tools off but `WebSearch` and `WebFetch` (`--tools`); only those and the unit server's tools allowed. A job without tools (`tools = false`) may `Read` only its image's folder. |
| Codex | `--sandbox read-only`, shell off, live web search on, approvals never asked; only the unit server's tools approved. |
| Copilot CLI | Only the unit server's tools, `web_search` and `web_fetch` available (`--available-tools`) and allowed (`--allow-tool unit`, the built-in GitHub server that serves `web_search`, `web_fetch`, `--allow-all-urls`); DIRA refuses any other permission request. |

Set `[ablation] web = false` to keep every job off the web; the CLIs then get only the unit
server's tools.

The labelers still read text you and other agents write: `BRIEF.md`, `JUDGE.md`, notes and
task lines. A job can only read imagery and DIRA's memory and write labels, notes and tasks,
so text that misleads an agent can at worst cost labels, not files or secrets. Review briefs and notes from sources you do not
trust. With the web on, agents also read pages they find, and a fetch can carry a site's
coordinates or the brief's text to the page's server; turn `web` off for imagery or briefs
that must stay private.

DIRA runs `dira/pipeline.py` as Python, and run folders and model bundles hold pickled models
that run code when loaded. Open only projects, runs and bundles you trust.

## Develop

Run `uv sync` to install dependencies, then `make verify` to run all checks: Ruff, ty, pytest,
Bandit, and pip-audit. The test suite is expected to finish in under 30 seconds.

Tests must never call a real coding CLI. `tests/fixtures/fake_cli.py` stands in for all three
supported CLIs.

DIRA is available under the [MIT license](LICENSE). [NOTICE.md](NOTICE.md) credits the
third-party imagery and map data in the README's images.

## Contributing

This project welcomes contributions and suggestions. See [CONTRIBUTING.md](CONTRIBUTING.md) for
the Contributor License Agreement, how to set up, and what a pull request needs. Changes are
listed in [CHANGELOG.md](CHANGELOG.md).

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
