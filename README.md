# DIRA

![DIRA: over Kariobangi and Dandora in Nairobi, a class map of buildings, vegetation, bare ground and roads laid as a mosaic in honey, black, green and cobalt, with the DIRA wordmark and the Microsoft AI for Good Lab lockup over its darkened left; a light slider line with a drag handle cuts it from the raw aerial view of the Nairobi River valley and Dandora on the right, where a few pins mark labeled buildings and vegetation.](docs/assets/dira-cover.png)
*Dira* is Swahili for compass.

DIRA (Distributed Imagery Reasoning Agents) turns remote sensing imagery into a map by using Vision-language models to create and improve on its own labels. It connects to your coding assistant through the Model Context Protocol (MCP).

DIRA can be used in Copilot CLI, Claude Code, or Codex. You design the loop with your coding assistant: a `Dataset` reads your imagery, an `Encoder` turns it into features, a `Trainer` learns a map from the labels, and `Samplers` decide where to label next, for example a judge that reviews the map and posts search tasks. DIRA assigns those tasks in parallel to VLMs for labeling, and fits the `Trainer` on the labels to create a map that is used to generate feedback and prepare the next iteration of labeling. This process does not require ground-truth data and instead relies on the VLM's reasoning capability and feature-label alignment to generate feedback.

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

![DIRA workflow: a Seed of random sites starts the loop as the first Tasks. The Dataset serves imagery to the VLM labelers and, through the Encoder, features to the Trainer. Blue arrows show the loop: labelers work the Tasks in parallel, the Trainer learns a Map of classes and uncertainty, and the Samplers read the map and post the next tasks: the judge sampler reviews the map and names what to find, the mistake sampler flags labels the model disputes, and the uncertainty sampler picks the least certain sites.](docs/assets/dira-workflow.svg)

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

### Map your own imagery

Ask your coding assistant to map your imagery, one file or many:

> Use DIRA to map crop land in @data/s2/

The assistant works with you:
1. Reads the facts of your files and asks what you want to map.
2. Designs each part of the loop with you, for your task, and writes them in `dira/pipeline.py`.
3. Tests each part with `check`.
4. Runs a small trial of two or more iterations, at a size you pick, to prove the loop works.
5. Starts the big run after your yes, and reports progress after each iteration.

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
- `pipeline.py` holds the dataset, encoder, trainer, and samplers of your loop.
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

Starting an existing run resumes it without repeating finished jobs, with the settings it was
created with: to map the same imagery differently, give the new run its own `name`. A trial run
is `<name>-trial` and starts fresh each time.

## Customize DIRA

DIRA ships the contracts of the loop's parts and no implementation of them: your assistant
writes each part for your task in `dira/pipeline.py`. The `dira://contracts` resource has the
full reference. [examples/](examples/README.md) holds parts that earlier versions shipped, as
code to read or copy, not to import.

```python
import dira


class MyDataset(dira.Dataset):
    """How the imagery is read."""
    def read(self, lon, lat, width_m, bands=None, times=None, px=None): ...


class MyEncoder(dira.Encoder):
    """What describes each unit."""
    def encode_all(self): ...           # (n_units, d) float32


class MyTrainer(dira.Trainer):
    """What learns the map."""
    def fit(self, X, y, w): ...         # a model with predict_proba(X)


class MySampler(dira.Sampler):
    """Where to label next."""
    def pick(self, ctx, n): ...         # dira.Pick items, best first


def build(cfg) -> dira.Pipeline:
    p = cfg["project"]
    data = MyDataset(...)
    return dira.Pipeline(name=cfg.name, classes=list(p["classes"]), datasets=[data],
                         encoder=MyEncoder(), trainer=MyTrainer(), samplers=[MySampler()])
```

### Dataset: read the imagery

A `Dataset` declares its bands and the unit size, then implements `read(lon, lat, width_m, bands=None, times=None, px=None)`: a square of imagery around a WGS84 point, only the bands asked for, at the native resolution or `px` pixels per side. Datasets need not share a grid, so a basemap, another period, or another region plug in the same way, and every `read` names its place: `lon` and `lat` (the labeler's site, or with `[ablation] at` any other place), or a `path` of the region's quadtree. A path alone moves the labeler to that view and shows it, of any dataset; a path with `x` and `y`, percent of that view, names a spot that `read` turns into lon and lat. A claimed task gives its site's lon and lat and its view, the smallest quadtree view around the site, so a labeler zooms out and in from there; no view shows the map. A dataset with `site_only = True` reads only at the site. The pipeline's own imagery also declares where the map lies (`crs` and `bounds`); DIRA lays the grid of units and tiles over it and finds the units with imagery; cross-validation holds out whole tiles.

For areas too large for one array, a dataset sets `tiled = True`. No array spans every unit then: each iteration maps and samples whole tiles, every one that has arrived or at most `[project] max_tiles` of them (new tiles until the cap, then the 10% with the lowest class entropy in the last map give way to tiles never mapped), and a tile arriving mid-run joins at the next map. Features are encoded and cached per tile (`encode_box`; `[project] cache_gb` caps that cache, dropping the tiles read longest ago, and `keep_maps` keeps only the latest iterations' maps), the export writes one COG per tile, and `dira.predict` maps whole tiles with a saved model bundle, for example on a cluster.

### Encoder: turn imagery into features

An `Encoder` provides `encode_all()`, which returns a `float32` array with shape `(n_units, d)`.
Each row describes one unit using `d` features.

Any encoder that uses PyTorch must run in a separate process that writes a `.npy` file for
DIRA to memory-map.

### Samplers: choose where to label next

A `Sampler` provides `pick(ctx, n)` and returns `dira.Pick`s, best first: a unit to label
(`location`) or an area to search (`path`), with `meta` for the task line (`meta["hint"]` for an
area, `meta["review"]` to review a label). DIRA keeps the first `n` it can use, and each task
names the sampler that posted it. The `ctx` object holds the model's `predicted_probs`, the
`features`, the `labels`, a seeded `rng`, and the whole `project`.

`Pipeline.samplers` runs in order after each training step. A sampler with `seeds = True` also
fills the first batch, before any map exists, e.g. from a fixed list of sites. A sampler with `judge = True`
can have a VLM judge review the map once per epoch and turn its findings into search tasks
(`dira.judge`), and the out-of-fold predictions of each iteration let a sampler post reviews of
the labels the model disputes.

### Trainer: learn from the labels

A `Trainer` provides `fit(X, y, w) -> model`. The returned model must provide `predict_proba`.
For example, you can use XGBoost:

```python
import dira
import xgboost as xgb


class XGBoostTrainer(dira.Trainer):
    def fit(self, X, y, w):
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, colsample_bytree=0.3, n_jobs=4)
        clf.fit(X, y, sample_weight=w)
        return clf
```

An epoch is `iters_per_epoch` iterations (default `min(max_iters, 3)`). A judging sampler runs
once at the end of each epoch; the other samplers run after every iteration. Set
`iters_per_epoch = 0` in `[project]` to run without the judge.

Use the `[advanced]` section of `dira/config.toml` to override loop constants such as
`timeout_s`, `effort`, `min_sep_m`, `similarity_uncertainty_split`, and `early_stop` (`false`
runs to the iteration cap instead of stopping on a plateau). An unknown key stops the run. The first batch puts one site in
each of `batch_size` random tiles, unless a sampler seeds it.

For controlled comparisons, `[project] seed_from = "<run directory>"` starts a run from another
finished run's first batch: the donor must map the same imagery with the same seed, and its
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
| `at` | `true` | `read` reads only at the labeler's site. |
| `notes` | `true` | No `write_memory`; `read_memory` shows no notes. |
| `history` | `true` | Task lines and records show no earlier labels, reasons, or reviews. |
| `mistakes` | `true` | No reviews of disputed labels; `review_mistake` is not offered. |
| `holdout_tiles` | `[]` | Tile ids (`r{row}c{col}` on one image) the loop never samples; the map still covers them. |
| `patch_units` | `8` | Half-width, in units, of the fixed image `tools = false` sends. |
| `web` | `true` | No agent, labeler or judge, can search or fetch the web. |
| `abstain` | `true` | Labelers cannot answer `unknown`: the prompt asks for a class and the answer schema allows only the class names. |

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
