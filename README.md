# DIRA

![DIRA cover: a land-cover map of Kariobangi and Dandora, Nairobi, beside the aerial photo it came from.](docs/assets/dira-cover.png)
*Dira* is Swahili for compass.

Distributed Imagery Reasoning Agents (DIRA) is a feedback loop for mapping Earth observation
imagery with vision-language model agents. At the start of each iteration, **Samplers** select
a collection of locations to inspect and DIRA assigns each place to a **Labeler**. Labelers work in parallel
in separate sessions, using a shared brief of instructions that describe how to approach the annotation task.

Given the broad set of annotation tasks in Earth Observation, DIRA provides flexible tools for the Labelers to interact and explore provided imagery and data. For example, when mapping crop types, a Labeler can use `read` to compare images of the same field from different dates in the **Dataset**. A local crop calendar in the brief can help the Labeler distinguish winter wheat from maize by when each greens up. Using these crop labels together with imagery features from the **Encoder**, the **Trainer** fits a model to predict crop types beyond the fields the Labelers have inspected. The **Samplers** can in turn use those predictions to select sites for the next round of annotation, including places where the model is uncertain.

## Install

Since DIRA is configured through a coding agent, start by making sure you have
a signed-in CLI available on your machine. On Linux and macOS, DIRA works with GitHub Copilot
CLI, Claude Code, or Codex, whereas on Windows 11 x64 it runs in PowerShell with the native
GitHub Copilot CLI (`copilot.exe`, installed via `winget install GitHub.Copilot` or from its
GitHub releases, since an npm `copilot.cmd` installation alone is not sufficient for launching
sub-agents), as Claude Code and Codex have not yet been tested on Windows.

With Git, Python 3.12 to 3.14, and [uv](https://docs.astral.sh/uv/) available, you can
install DIRA directly from GitHub using the same commands across Linux, macOS, and Windows:

```console
uv tool install --from git+https://github.com/microsoft/DIRA.git dira-mcp
dira --help
uv tool upgrade dira-mcp   # later, to update
```

If your shell (especially PowerShell on Windows) cannot find `dira` right after installation,
run `uv tool update-shell` once and open a new terminal.

<details>
<summary>Install with pip instead</summary>

```console
git clone https://github.com/microsoft/DIRA.git
cd DIRA
```

On Linux or macOS:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/dira --help
```

On Windows, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\dira.exe --help
```

When registering DIRA below, replace the `dira` executable after `--` with the full path to
the executable you just tested, quoting the path if it contains spaces, so your agent can
locate the virtual environment outside this shell.

</details>

Once `dira --help` lists the available commands, register DIRA as a Model Context Protocol
(MCP) server in the coding CLI you plan to use so that the agent can discover and call
its tools:

| Agent | Registration command |
|---|---|
| GitHub Copilot CLI | `copilot mcp add dira -- dira serve` |
| Claude Code | `claude mcp add --scope user dira -- dira serve` |
| Codex | `codex mcp add dira -- dira serve` |

For coding CLIs that have no `mcp add`, paste this into its MCP configuration:

```json
{ "mcpServers": { "dira": { "command": "dira", "args": ["serve"] } } }
```

Before pointing DIRA at your own imagery, it is worth verifying that the agent can reach
the server without starting a run. Open a new agent session in your project folder and ask:

> Read `dira://contracts` from the DIRA server and show me the Dataset's `read` signature.

If the connection is working, the agent will return a signature containing `box`, `bands`,
and `dates`. Otherwise, confirm that the registered `dira` executable runs in the same shell
environment from which you launch the agent.

## Map your own imagery

With the server connected, you can point your agent at a local file or folder of imagery
and describe the map you want to build. For example, if you have a folder of Sentinel-2
observations covering a growing season, you might start with a request like this:

> Use DIRA to map winter wheat and maize in `data/s2/`. Use “other” for the rest of the
> landscape. Start with a small trial so I can inspect the labels before we map the region.

Substitute `data/s2/` with your own imagery, keeping in mind that the selected views will be
sent to your model provider (see [Security](#security)). From there, the agent inspects
the imagery's bands, dates, and spatial extent, and works with you to settle on the target
region, class definitions, and any domain guidance that should go into the Labelers' brief,
such as local emergence or harvest dates that separate similar crops.

Once the setup is agreed on, the agent writes the pipeline in `dira/pipeline.py` and runs
`check` to verify that each component loads and reads data properly. Because `check` does not
run the vision-language agents themselves, a small live trial is the best way to see how
Labelers interpret your brief on real views of the imagery. By default, a trial runs two
iterations with two Labelers per iteration under your signed-in model account, updating three
files in `dira/out/<name>-trial/` (for example `dira/out/crops-trial/`) after each iteration:

| File | Contents |
|---|---|
| `map.tif` | Predicted class (band 1) and confidence as a percentage (band 2) for the mapped area. |
| `labels.parquet` | The points and polygons drawn by Labelers, including notes, in WGS84 GeoParquet. Each record identifies its job and iteration. |
| `report.md` | Label counts, changes in the map between iterations, class shares, token use, and reported cost. |

Before approving a full run, open `labels.parquet` and `map.tif` over the source imagery in a
GIS to check whether the annotations match what is visible on the ground. For instance, if
fields labeled as maize appear already harvested before maize normally matures in your region,
you can inspect the earlier dates and refine the brief with the agent before scaling up.
While `report.md` tracks whether the predicted map is still changing between iterations,
stability alone does not measure accuracy, which still requires independent reference data.

To illustrate how these outputs evolve over a longer run, the animation below shows a
ten-iteration land-cover mapping run on NAIP aerial imagery of Talbot County, Maryland, with
accumulated labels on the left and the predicted map on the right.

![Talbot County aerial imagery with class-colored labels on the left and the predicted land-cover map over ten iterations on the right.](docs/assets/dira-labeling.gif)

## How it works

The schematic below, adapted from the DIRA paper, shows the same workflow at two levels of
detail: the upper panel traces how parallel labeling, model training, and active sampling
interact across iterations, while the lower panel follows a single Labeler as it zooms in and
checks a vegetation index before deciding whether a site is water.

[![DIRA paper figure. Above: labelers inspect imagery in parallel, the trainer learns a map from their labels and encoded features, and samplers select the next batch of tasks. Below: one labeler zooms in and checks a vegetation index before deciding whether a site is water.](docs/assets/dira-loop.png)](docs/assets/dira-loop.png)


## Customize DIRA

Because the agent generates your workflow in `dira/pipeline.py`, you can inspect and
modify any part of the loop directly rather than treating it as a black box. DIRA defines the
interfaces for four interchangeable components and ships [reference examples](examples/README.md)
that you can adapt to your own data and you can change any of the defaults. If you only want to
collect georeferenced annotations without training a map, you can also omit the Encoder and
Trainer altogether and set `unit_m` to the size of the square each Labeler should inspect.

| Component | What it decides | Example |
|---|---|---|
| Dataset | How to read an area, band or date from your imagery | [Sentinel imagery](examples/dira_examples/datasets/sentinel.py) |
| Encoder | What features describe each map pixel | [Band and neighborhood statistics](examples/dira_examples/encoders/pixels.py) |
| Trainer | How to learn class predictions from features and labels | [Random forest](examples/dira_examples/trainers.py) |
| Sampler | Which places to send to labelers next | [Map uncertainty](examples/dira_examples/samplers/uncertainty.py) |

Because these components are decoupled, you can change how imagery is read without changing
how locations are sampled, and vice versa. For example, switching the crop-mapping project
from Sentinel-2 to Landsat mainly involves updating the Dataset: whereas the Sentinel-2
reader maps `red` to `b04` and scales reflectance by `0.0001`, the [Landsat reader](examples/dira_examples/datasets/landsat.py)
handles Landsat's band names, scaling factors, and offsets, after which running `check`
verifies the new reader against your files before any Labelers are launched.

Conversely, if your imagery stays the same and you want to change which locations are
inspected next, you only need to adjust the Sampler. While the uncertainty sampler prioritizes
locations where the model is least confident, the [disagreement sampler](examples/dira_examples/samplers/disagreement.py)
revisits labeled points where the current map predicts a different class, such as a field
previously labeled as winter wheat that the model now classifies as maize, so that another
Labeler can take a second look.

For the exact Python interfaces, ask your agent to read `dira://contracts`. If your custom
pipeline imports additional libraries, install them into the same Python environment that runs
`dira serve`.

### Project files and settings

Alongside `dira/pipeline.py`, the agent stores your project settings in `dira/config.toml`
through `setup`, while any shared instructions for the Labelers live in the optional
`dira/BRIEF.md`. For the crop-mapping example, the configuration might look like the
following, using the projected coordinate system and bounds of your own study area:

```toml
[project]
imagery = ["data/s2/"]          # files, folders or patterns the datasets read
classes = ["winter wheat", "maize", "other"]
labelers = 9                    # places to label per iteration
max_iters = 5                   # maximum iterations for this run
region = { crs = "EPSG:32637", bounds = [250000, 0, 260000, 10000] }  # meters

[runner]
name = "copilot"                # copilot | claude | codex
labeler_model = "gpt-6-astra"

[labeler]
capabilities = ["web"]          # web search and fetch
image_budget = 40               # the most images a labeler may view per task
```

Without `image_budget`, labelers can view any number of images. With it, each labeler's prompt
states the budget, every image `read` returns counts toward it, and `read` refuses further images
once it's used up. Tables and `draw` don't count.

By default, a mapping run stops once less than 1% of the map changes for three consecutive
iterations, when the Samplers return no further locations, or when `max_iters` is reached.
DIRA keeps each run's frozen settings, labels, and job transcripts under `dira/runs/<name>/`
and writes its exported products to `dira/out/<name>/`, so giving a new experiment its own
`name` keeps its outputs separate from earlier runs. Any defaults you want to share across
projects can be placed in `~/.config/dira/config.toml` (or `$XDG_CONFIG_HOME/dira/config.toml`
when set; on Windows, `~` resolves to `%USERPROFILE%`).

## Security

Because Labelers run unattended under your signed-in account, DIRA restricts their tool access
so that they cannot run shell commands or edit local files, though they can still read the
imagery, briefs, and notes provided to the run. Moreover, when web access is enabled, an
agent's search or fetch requests to external sites can expose coordinates or text from your
brief, so you should not use DIRA with imagery or instructions that must remain private.

In addition, `dira/pipeline.py` executes as local Python code on your machine and saved run
folders can contain pickled models, so always review pipelines and only open runs from
sources you trust.

Copilot jobs use a scratch `COPILOT_HOME` when DIRA can carry over your sign-in: an explicit
`COPILOT_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN`, otherwise the selected account's token in
your Copilot `config.json`, passed only through the environment. Codespaces' injected
`GITHUB_TOKEN` ranks below your stored sign-in. If neither is available, jobs keep your
configured Copilot home, which can load your personal hooks, plugins and MCP servers. Set
`COPILOT_GITHUB_TOKEN` to keep jobs isolated. DIRA deletes scratch homes after each job.

## Contributing

This project welcomes contributions and suggestions. [CONTRIBUTING.md](CONTRIBUTING.md) covers
setup, the code map, real test runs, the Contributor License Agreement and pull requests.
Changes are listed in [CHANGELOG.md](CHANGELOG.md). DIRA is available under the
[MIT license](LICENSE), and [NOTICE.md](NOTICE.md) credits the third-party imagery and map data
in this README's images.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
