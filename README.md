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

![DIRA workflow: a Seed of random sites starts the loop as the first Tasks. The Dataset serves imagery to the VLM labelers and, through the Encoder, features to the Trainer. Blue arrows show the loop: labelers work the Tasks in parallel, the Trainer learns a Map of classes and uncertainty, and the Samplers read the map and post the next tasks: the judge sampler reviews the map and names what to find, the disagreement sampler flags labels the model disputes, and the uncertainty sampler picks the least certain sites.](docs/assets/dira-workflow.svg)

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
| `report.md` | Iterations showing label counts, how much of the map changed, tokens and reported cost, followed by class shares. |
| `diagnostics.html` | A diagnostics page to analyze both the produced memory and latency. |

### Project files and defaults

DIRA stores project state in the project's `dira/` folder:

- `config.toml` stores settings.
- `pipeline.py` holds the dataset, encoder, trainer, and samplers of your loop.
- `BRIEF.md` holds the labelers' brief, if you use one.
- `cache/` holds prepared imagery and cached data.
- `runs/<name>/` holds labels, agent memory, and every job's transcript.
- `out/<name>/` holds the map, labels, report, and diagnostics page.

Machine-wide defaults for the runner and models go in `~/.config/dira/config.toml`:

```toml
[runner]
name = "copilot"            # copilot | claude | codex
labeler_model = "gpt-6-astra"
```

What a labeler may do beyond reading imagery and labeling goes in `[labeler]`, in the project's
`dira/config.toml` or the machine-wide one. All three capabilities are on by default:

```toml
[labeler]
capabilities = ["web", "memory", "notes"]  # web search and fetch, read notes, write notes
```

Without `memory`, the tool server leaves out `read_memory`, the prompt leaves out its rule,
and view captions leave out the count of notes. Without `notes`, it leaves out `write_memory`
and its rule. Without `web`, the CLI's web tools are off. `dira setup --labeler-capabilities`
and the `setup` tool set the list; an existing run keeps the list it was created with.

A sampler's agent jobs (`ctx.ask`) have no DIRA tools, so `[sampler] capabilities` has only
`web`, on by default; `--sampler-capabilities ""` turns it off. A sampler reads the list from
`ctx.capabilities` to write its prompt; the example judge mentions the web only when it's on.

Starting an existing run resumes it without repeating finished jobs, with the settings it was
created with: to map the same imagery differently, give the new run its own `name`. A trial run
is `<name>-trial`, starts fresh each time and is sized only by its own `iters` and `labelers`.

`[project] labelers` is how many tasks each iteration labels, and `max_iters` caps the
iterations. The label budget, `labelers × max_iters` unless `[advanced] n_max` sets it, counts
the places with a label: a relabel or a failed job adds none, and labels imported with
`continue_from` raise the budget by their count. The stop check runs once per iteration, so the
last batch can go past it.

## Customize DIRA

DIRA ships the contracts of the loop's parts and, apart from the `Sites` sampler and the
`Classify` annotator, no implementation of them: your assistant writes each part for your task
in `dira/pipeline.py`. The `dira://contracts` resource has the
full reference. [examples/](examples/README.md) holds parts that earlier versions shipped, as
code to read or copy, not to import.

```python
import dira


class MyDataset(dira.Dataset):
    """How the imagery is read."""
    def read(self, lon, lat, width_m, bands=None, time_indices=None, px=None): ...


class MyEncoder(dira.Encoder):
    """The map's pixels and what describes each."""
    layout = dira.Layout.over(crs, bounds, pixel_m)   # the map's pixels
    def encode(self, row0, col0, rows, cols): ...     # (rows * cols, d) float32


class MyTrainer(dira.Trainer):
    """What learns the map."""
    def fit(self, X, y, w): ...         # a model with predict_proba(X)


class MySampler(dira.Sampler):
    """Where to label next."""
    def pick(self, ctx, n): ...         # dira.Pick items, best first


def build(cfg) -> dira.Pipeline:
    p = cfg["project"]
    data = MyDataset(...)
    # to only label given places and make no map, leave out encoder and trainer and pass
    # samplers=[dira.samplers.Sites([(lon, lat), ...])]
    return dira.Pipeline(name=cfg.name, classes=list(p["classes"]), datasets=[data],
                         encoder=MyEncoder(), trainer=MyTrainer(), samplers=[MySampler()])
```

`Pipeline(unit_m=...)` sets the side of the square a labeler labels, in meters. It is a setting
of the run, the same in every dataset, so datasets of different resolutions share one labeled
square. Without it, the square is the encoder's map pixel; a pipeline without an encoder must
give it.

### Dataset: read the imagery

A `Dataset` declares its bands, then implements `read(lon, lat, width_m, bands=None, time_indices=None, px=None)`: a square of imagery around a WGS84 point, only the bands asked for, at the native resolution or `px` pixels per side. Every image a labeler sees asks for 448 pixels a side, however wide, so serve wide reads from overviews; there is no cap on the width. Datasets need not share a grid, so a basemap, another period, or another region plug in the same way, and every `read` names its place: `lon` and `lat` (the labeler's site, or any other place), or a `path` of the region's quadtree. A path alone moves the labeler to that view and shows it, of any dataset; a path with `x` and `y`, percent of that view, names a spot that `read` turns into lon and lat. DIRA assigns each labeler job one task, and the prompt gives its site's lon and lat and its view, the smallest quadtree view around the site, so a labeler zooms out and in from there; a region task has no site yet, and its labeler moves through views inside the region and places one with `pin`. No view shows the map. A dataset with `site_only = True` reads only at the site. The pipeline's own imagery also declares the region (`crs` and `bounds`), which the quadtree views split. DIRA lays no grid over it and reads nothing up front: labels, picks and tasks are WGS84 places, and DIRA looks for imagery only at the places it uses, with one small read of the labeled square. Many files read as one image through a GDAL VRT, or through a dataset that picks the files a read needs. GDAL also reads each array of a Zarr store as an image, with the array's other dimensions, such as time, spread over the bands; `inspect` lists them under `dims`. Sharded Zarr v3 stores need GDAL 3.13 or later, and the rasterio 1.5 wheels ship GDAL 3.12.

`inspect` shows all coordinate values for Zarr and netCDF dimensions with up to 12 entries. For longer dimensions it reports the total `count`, the `first` three values and the `last` three values, in band order.

### Encoder: turn imagery into features

An `Encoder` sets the map's pixels and describes each one. It declares `layout`, a
`dira.Layout` (CRS, transform, height and width; `Layout.over(crs, bounds, pixel_m)` makes
square pixels over the region), and provides `encode(row0, col0, rows, cols)`, which returns a
`float32` array with shape `(rows * cols, d)` for one window of map pixels. One map pixel is one
row of features, so the map is as fine as the encoder: one input pixel, a model's patch, or a
whole image. A pixel whose features are all NaN has no imagery and gets no class.

Each iteration encodes and predicts the windows that `windows(iteration, rng)` returns, every
256 x 256 window of the layout by default, and keeps each window's features in the run, so a
window is encoded once. On a map of many pixels, return fewer windows, such as a fresh random
set each iteration, to keep iterations fast: samplers pick from what an iteration mapped, and
`dira export --full` maps every window with the last model.

Any encoder that uses PyTorch must run in a separate process that writes a `.npy` file for
DIRA to memory-map.

### Samplers: choose where to label next

A `Sampler` provides `pick(ctx, n)` and returns `dira.Pick`s, best first. Every pick is a label
task: a WGS84 place to label (`lon`, `lat`) or a region to search (`view_path`), with an optional
`hint` on what to look for. A labeled place can be picked again: its labeler sees the earlier
labels, and the newest label wins. DIRA keeps the first `n` picks it can use, and each task names
the sampler that posted it. The `ctx` object holds the iteration's map, row for row: `places`
(lon and lat of each mapped pixel), the model's `predicted_probs` and the `features`; and the
`labels` (with each label's `row`), the `dataset`, a seeded `rng`, and the whole `run`; `ctx.ask(prompt, schema, image)` runs one
agent job, for a sampler that needs a VLM, such as the judge in the examples.

`Pipeline.samplers` runs in order after each training step. Before the first map, the context
has no predictions (`places`, `predicted_probs` and `features` are None): a sampler handles that
in `pick`, for example with `dira.samplers.random_picks(ctx, n)` for random places with imagery
in the region, or returns nothing and leaves the batch to the samplers after it. `dira check`
asks every sampler once without predictions.

### Sites and runs that only label

The `dira.samplers.Sites([(lon, lat), ...])` sampler labels given WGS84 points, one task at
each. A point outside the region or without imagery is skipped, a repeated point is labeled
once, and a place that already has a label, also one from `continue_from`, is not picked
again. Like any sampler it fills at most a batch, `labelers` tasks, per iteration, so 40 sites
with 4 labelers take 10 iterations, and sites count against the label budget like any other
label. Put it first in `Pipeline.samplers` to label the sites before the other samplers pick.
A site whose job failed stays an open task and is labeled again in the next iteration.
`dira check` warns when the caps leave sites unlabeled.

The encoder and trainer are optional, as a pair: a pipeline with neither only labels. Its run
makes no map and no `map.tif`, and its samplers never get predictions. Any run stops when
its samplers return no pick and no task is open, so a run with only `Sites` stops once its sites
are labeled; otherwise it stops at a cap (`n_max`, `max_iters`). Picks DIRA cannot use, such as
places without imagery, keep the run going.

### Annotator: what a labeler answers

An `Annotator` decides what a labeler makes of its task and how DIRA saves the answer. Its
`instructions` are the prompt's "What to answer" section, its `schema` shapes the job's answer,
and its `ingest` turns one finished job into label rows and the note that closes the task. It
returns at least one row, also for an answer such as "nothing here", because samplers pick a
place without rows again. `Pipeline.annotator` defaults to `dira.Classify`, which asks for one
class for the square at the task's site. To add to its instructions, subclass it:

```python
import dira


class Careful(dira.Classify):
    def instructions(self, pipeline):
        return super().instructions(pipeline) + "Answer unknown unless you see the field's edges.\n"


# dira.Pipeline(..., annotator=Careful())
```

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

The train step fits the `Trainer` on every label (the newest per place), with the features of
the map pixel that holds it, and predicts the iteration's windows. A run stops when under 1% of
the pixels mapped in two iterations change class three iterations in a row (`eps`), or at the
label or iteration cap.

Use the `[advanced]` section of `dira/config.toml` to override loop settings such as
`timeout_s`, `effort`, `min_sep_m`, `eps`, and `early_stop` (`false` runs to the iteration cap
instead of stopping when the map settles). An unknown key stops the run.

DIRA keeps no model prices: `status` and `report.md` show each run's tokens, and the cost in
dollars only where the CLI reports it (Claude Code does).

## Security

DIRA runs your coding CLI unattended, many jobs at once, so each job gets only DIRA's own tools:
`read`, `pin` for a region task, and `read_memory` and `write_memory` when `[labeler]
capabilities` has `memory` and `notes`. It also gets the CLI's web search and page fetch unless
`capabilities` leaves out `web`. A sampler's `ask` job gets none of DIRA's tools, and the web
unless `[sampler] capabilities` leaves it out. DIRA's tool server serves its tools over HTTP
on `127.0.0.1`, with a token for each job. No job gets a shell or file edits:

| CLI | How |
| --- | --- |
| Claude Code | Built-in tools off but `WebSearch` and `WebFetch` (`--tools`); without the web, every built-in tool is off. Only those and the tool server's tools allowed. A job with an image may `Read` only its image's folder. |
| Codex | `--sandbox read-only`, shell off, live web search on (off without the web), approvals never asked; only the tool server's tools approved. |
| Copilot CLI | Only the tool server's tools, `web_search` and `web_fetch` available (`--available-tools`) and allowed (`--allow-tool unit`, the built-in GitHub server that serves `web_search`, `web_fetch`, `--allow-all-urls`); DIRA refuses any other permission request. Without the web, the built-in servers are off. |

Copilot CLI has no switch for the hooks, plugins and MCP servers in your `~/.copilot`, so DIRA
starts each Copilot job with a scratch configuration folder (`COPILOT_HOME`) and deletes it
afterwards. None of your personal Copilot setup loads in a job, and jobs stay out of your
session history. A job signs in with the token variable you set (`COPILOT_GITHUB_TOKEN`,
`GH_TOKEN` or `GITHUB_TOKEN`), else with the token `copilot login` stored in
`~/.copilot/config.json`, which DIRA passes in the job's environment and never writes to disk.
Where `copilot login` keeps the token in the system keychain, DIRA cannot read it and jobs run
with your own `~/.copilot`: set `COPILOT_GITHUB_TOKEN` to keep your setup out of them. What you
set in `~/.copilot/settings.json`, such as a proxy, does not apply to jobs; the CLI's
environment variables (`HTTPS_PROXY`, `COPILOT_PROVIDER_*`) do.

The labelers still read text you and other agents write: `BRIEF.md`, notes and task lines. A job can only read imagery and DIRA's memory and write labels, notes and tasks,
so text that misleads an agent can at worst cost labels, not files or secrets. Review briefs and notes from sources you do not
trust. Agents also read pages they find, and a fetch can carry a site's coordinates or the
brief's text to the page's server: do not use DIRA on imagery or briefs that must stay private.

DIRA runs `dira/pipeline.py` as Python, and run folders hold pickled models that run code when
loaded. Open only projects and runs you trust.

## Develop

Run `uv sync`, then `make verify`. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, including
laptops that block PyPI, a map of the code, real test runs, and pull requests.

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
