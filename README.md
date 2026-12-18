# DIRA: AI agents for mapping satellite imagery

[![arXiv](https://img.shields.io/badge/arXiv-2612.19155-b31b1b.svg)](https://arxiv.org/abs/2612.19155)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)

![DIRA cover: a land-cover map of Kariobangi and Dandora, Nairobi, beside the aerial photo it came from.](docs/assets/dira-cover.png)
*Dira* is Swahili for compass.

Distributed Imagery Reasoning Agents (DIRA) is a feedback loop for mapping Earth observation
imagery with vision-language model agents. At the start of each iteration, **Samplers** select
a collection of locations to inspect and DIRA assigns each place to a **Labeler**. Labelers work in parallel
in separate sessions, using a shared brief of instructions that describe how to approach the annotation task.

Given the broad set of annotation tasks in Earth Observation, DIRA provides flexible tools for the Labelers to interact and explore provided imagery and data. For example, when mapping crop types, a Labeler can use `read` to compare images of the same field from different dates in the **Dataset**. A local crop calendar in the brief can help the Labeler distinguish winter wheat from maize by when each greens up. Using these crop labels together with imagery features from the **Encoder**, the **Trainer** fits a model to predict crop types beyond the fields the Labelers have inspected. The **Samplers** can in turn use those predictions to select sites for the next round of annotation, including places where the model is uncertain.

## Install

You set up DIRA through a coding agent, so you need a coding CLI that is signed in. On Linux
and macOS, DIRA works with GitHub Copilot CLI, Claude Code or Codex. On Windows 11, use
PowerShell and the native Copilot CLI, `copilot.exe`, from `winget install GitHub.Copilot` or
its GitHub releases. An npm `copilot.cmd` garbles multi-line prompts, and Claude Code and Codex
are untested on Windows.

With Git, Python 3.12 to 3.14 and [uv](https://docs.astral.sh/uv/), install DIRA from GitHub
with the same commands on Linux, macOS and Windows:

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

Check that your agent reaches the server before you start a run. Open a new agent session in
your project folder and ask:

> Call the DIRA server's `contracts` tool and show me the Dataset's `read` signature. Do not
> use the shell.

If the connection is working, the agent will return a signature containing `box`, `bands`,
and `dates`. If the agent says it has no DIRA tools, or answers by running `dira` in a shell,
confirm that the registered `dira` executable runs in the same shell
environment from which you launch the agent.

## Map your own imagery

With the server connected, you can point your agent at a local file or folder of imagery
and describe the map you want to build. For example, if you have a folder of Sentinel-2
observations covering a growing season, you might start with a request like this:

> Use DIRA to map winter wheat and maize in `data/s2/`. Use “other” for the rest of the
> landscape. Start with a small trial so I can inspect the labels before we map the region.

Substitute `data/s2/` with your own imagery, keeping in mind that the selected views will be
sent to your model provider (see [Security and privacy](#security-and-privacy)). From there, the agent inspects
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

The figure below comes from the [DIRA paper](https://arxiv.org/abs/2612.19155).
The upper panel shows Labelers working in
parallel, the Trainer learning a map from their labels, and Samplers picking the next places.
The lower panel follows one Labeler as it zooms in and checks a vegetation index before it
decides whether a site is water. The paper's version also has search tasks and lets a Labeler
abstain. This version gives every Labeler a place and asks it to label that place.

[![DIRA paper figure. Above: labelers inspect imagery in parallel, the trainer learns a map from their labels and encoded features, and samplers select the next batch of tasks. Below: one labeler zooms in and checks a vegetation index before deciding whether a site is water.](docs/assets/dira-loop.png)](docs/assets/dira-loop.png)


## Customize DIRA

Because the agent generates your workflow in `dira/pipeline.py`, you can inspect and
modify any part of the loop directly rather than treating it as a black box. DIRA defines the
interfaces for four interchangeable components and ships [reference examples](examples/README.md)
that you can adapt to your own data and you can change any of the defaults. To collect labels
without training a map, leave out the Encoder and Trainer, set `unit_m` to the size of the
square each Labeler inspects, and use a Sampler that picks places without a map.

| Component | What it decides | Example |
|---|---|---|
| Dataset | How to read an area, band or date from your imagery | [Sentinel-2 imagery](examples/parts/sentinel.py) |
| Encoder | What features describe each map pixel | [TESSERA embeddings](examples/parts/tessera.py), [band and neighborhood statistics](examples/parts/pixels.py) |
| Trainer | How to learn class predictions from features and labels | [Random forest](examples/parts/trainers.py) |
| Sampler | Which places to send to labelers next | [Map uncertainty](examples/parts/uncertainty.py), [fixed sites](examples/parts/sites.py) |

Because these components are decoupled, you can change how imagery is read without changing
how locations are sampled, and vice versa. The [examples](examples/README.md) show this on the
use cases of the [DIRA paper](https://arxiv.org/abs/2612.19155):
six crop maps share one pipeline that only changes its imagery and
classes, a building map swaps the Dataset and Encoder for aerial photos, and three labeling
tasks drop the Encoder and Trainer and label fixed sites. Each example runs with one command and
reports its score next to the paper's.

For the exact Python interfaces, ask your agent to call DIRA's `contracts` tool (also served as
the `dira://contracts` resource for agents that read MCP resources). If your custom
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
capabilities = ["web"]          # the default: web search and fetch; [] turns it off
image_budget = 40               # the most images a labeler may view per task
image_px = 448                  # the longest side of each image, in pixels (64 to 2048)
```

Without `image_budget`, labelers can view any number of images. With it, each labeler's prompt
states the budget, every image `read` returns counts toward it, and `read` refuses further images
once it's used up. Tables, the labels listing and `draw` don't count. `setup` doesn't save
`image_budget`: add it to `dira/config.toml` yourself.

`image_px` sets the size of the images labelers see, 448 pixels by default. Some models, such as
Mistral, Gemini and Qwen, give image coordinates on a 0 to 1000 scale whatever the image size;
`image_px = 1000` makes a square view of one date 1000 by 1000 pixels, so they can point at pixels
in their own scale. Larger images cost more tokens.
Add it to `dira/config.toml` yourself too.

By default, a mapping run stops once less than 1% of the map changes for three consecutive
iterations, when the Samplers return no further locations, or when `max_iters` is reached.
`[advanced]` overrides loop settings such as `timeout_s` and `eps`. DIRA keeps each run's
settings, labels and job transcripts under `dira/runs/<name>/` and writes its outputs to
`dira/out/<name>/`. A run keeps the settings it was created with, so give a new experiment its
own `name`. Put defaults you share across projects in `~/.config/dira/config.toml` (or
`$XDG_CONFIG_HOME/dira/config.toml` when set; on Windows, `~` is `%USERPROFILE%`).

## Security and privacy

DIRA is a research tool that runs on your machine. It is not a hosted service.

### What DIRA reads, writes and starts

- **Reads:** the imagery your `dira/pipeline.py` reads, your project's `dira/` folder,
  `~/.config/dira/config.toml` if it exists, and, for Copilot jobs, the sign-in token in your
  Copilot `config.json` (see below).
- **Writes:** your project's `dira/` folder (settings, runs, cache, maps and reports), and a
  scratch folder for each labeler job under `~/.cache/dira/` (or `DIRA_CACHE`), which DIRA
  deletes after the job. The examples download their data to `~/.cache/dira/examples/`.
- **Starts:** your coding CLI for each labeler job, a `--version` check of each CLI, and one
  background process for each run. On Windows, it uses PowerShell to start that process and
  `taskkill` to stop it.
- **Network:** DIRA itself sends no telemetry and calls no web service. During a run, it serves
  its labeling tools on `127.0.0.1` at a random port, for its own labeler jobs. The coding CLIs
  send prompts and image crops to their AI service (Anthropic, GitHub Copilot or OpenAI) under
  your account. The examples download their data from `opendata.aiforgood.ai`.

### Agents and your account

Labeler and Sampler agents run unattended under your signed-in account. DIRA gives them only
its own tools: they cannot run shell commands or edit files, but they read the imagery, the
brief and the notes of the run. Web search and fetch are on by default. A search or fetch can
reveal a site's coordinates or your brief's text, a web page can try to steer an agent, and
Copilot agents can fetch any URL, including addresses on your local network. Turn web access
off with `capabilities = []` under `[labeler]` and `[sampler]`, and don't use DIRA on imagery
or briefs that must stay private.

`dira/pipeline.py` runs as Python on your machine, a brief goes into every agent's prompt, and
run folders hold pickled models. Open only pipelines, briefs and runs you trust.

Copilot jobs use a scratch `COPILOT_HOME` when DIRA can carry over your sign-in: an explicit
`COPILOT_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN`, otherwise the selected account's token in
your Copilot `config.json`, passed only through the environment. Codespaces' injected
`GITHUB_TOKEN` ranks below your stored sign-in. If neither is available, jobs keep your
configured Copilot home, which can load your personal hooks, plugins and MCP servers. On macOS,
Copilot keeps its sign-in in the keychain, so this is the usual case there. Set `GH_TOKEN` to
keep jobs isolated. It is the only token variable Copilot CLI passes on to `dira serve`. DIRA
deletes scratch homes after each job. Claude Code jobs load your Claude Code settings, hooks and
plugins unless `ANTHROPIC_API_KEY` is set.

### Run DIRA in a sandbox

We recommend that you run your coding assistant and DIRA in a sandbox, a container or a virtual
machine that can reach only your project and your imagery. GitHub Copilot CLI and Claude Code
both offer a sandbox mode; see their documentation.

### Your responsibility

- DIRA's agents act with your accounts and permissions, and they can make mistakes. Review your
  pipeline, brief and settings before a run, and check the labels and the map before you use
  them.
- Your image crops and brief go to your CLI's AI service, which may process them outside your
  region. Make sure this meets your organization's rules before you use DIRA on sensitive data.
- DIRA works with third-party software, services, models and data. Their own licenses and terms
  apply, and you are responsible for reviewing them.
- Follow all export laws that apply to you, including the U.S. Export Administration
  Regulations.
- DIRA is provided "as is", without warranty of any kind. See [LICENSE](LICENSE).

Maintainers review every change before it reaches `main`. To install a version you have
reviewed, add its commit to the install command:
`uv tool install --from git+https://github.com/microsoft/DIRA.git@<commit> dira-mcp`. Report
security vulnerabilities as [SECURITY.md](SECURITY.md) describes.

## Citation

If you use DIRA in your research, please cite the paper:

```bibtex
@misc{zaytar2026dira,
  title         = {DIRA: An Agentic Feedback Loop for Earth Mapping},
  author        = {Akram Zaytar and Nils Lehmann and Caleb Robinson and Rohan Sawahn and Gilles Q. Hacheme and Andres Hernandez and Josef Wagner and Girmaw A. Tadesse and Anthony Ortiz and Rahul Dodhia and Inbal Becker-Reshef and Juan M. Lavista Ferres},
  year          = {2026},
  eprint        = {2612.19155},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.19155}
}
```

## Contributing

This project welcomes contributions and suggestions. [CONTRIBUTING.md](CONTRIBUTING.md) covers
setup, the code map, real test runs, the Contributor License Agreement and pull requests.
DIRA is available under the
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
