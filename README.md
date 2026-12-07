# DIRA

![DIRA cover: a land-cover map of Kariobangi and Dandora, Nairobi, beside the aerial photo it came from.](docs/assets/dira-cover.png)
*Dira* is Swahili for compass.

DIRA (Distributed Imagery Reasoning Agents) turns remote sensing imagery into a map without
starting labels: vision-language model agents label places in parallel, a model learns a map
from their labels, and samplers pick where to label next. It runs as an MCP server in Copilot
CLI, Claude Code or Codex, where your coding assistant designs the loop with you.

## Install

You need Python 3.12 to 3.14, [uv](https://docs.astral.sh/uv/) or pip, and one coding CLI that is
signed in: GitHub Copilot CLI, Claude Code or Codex. While `microsoft/DIRA` is private, you also
need read access to it.

Install DIRA using uv and register it in the coding CLI you use:

```console
uv tool install --from git+https://github.com/microsoft/DIRA.git dira-mcp
uv tool upgrade dira-mcp                         # [OPTIONAL] Upgrade
claude mcp add --scope user dira -- dira serve   # Claude Code
copilot mcp add dira -- dira serve               # GitHub Copilot CLI
codex mcp add dira -- dira serve                 # Codex, shared with the ChatGPT app
```

Without uv, install the pinned versions with pip from a clone, then register `dira serve` the
same way:

```console
git clone https://github.com/microsoft/DIRA.git && cd DIRA
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

On Windows, use PowerShell and the native Copilot CLI, `copilot.exe`. DIRA starts it for its
sub-agents and ignores an npm `copilot.cmd`, which garbles multi-line prompts. Install it with
`winget install GitHub.Copilot` or from the
[releases](https://github.com/github/copilot-cli/releases). Run `uv tool update-shell` once if
PowerShell cannot find `dira` afterward. Claude Code and Codex are untested on Windows.

For coding CLIs that have no `mcp add`, paste this into its MCP configuration:

```json
{ "mcpServers": { "dira": { "command": "dira", "args": ["serve"] } } }
```

## Use

![DIRA workflow: the Samplers pick the first Tasks, places with imagery. The Dataset serves imagery to the VLM labelers and, through the Encoder, features to the Trainer. Blue arrows show the loop: labelers work the Tasks in parallel, the Trainer learns a Map of classes and confidence, and the Samplers read the map and post the next tasks. The samplers shown, a judge, a disagreement sampler and an uncertainty sampler, are examples you can copy.](docs/assets/dira-workflow.svg)

### From imagery to a map

On NAIP aerial imagery of Talbot County, Maryland, VLM labels accumulate on the left while
the predicted land-cover map improves on the right. No starting labels are supplied.

![NAIP mapping from start to finish: an aerial image gains class-colored label markers while the predicted map develops over ten iterations.](docs/assets/dira-labeling.gif)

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
| `labels.parquet` | Every label and note the labelers drew, as GeoParquet in WGS84: a point or polygon with its class, note, attributes, iteration and job. |
| `report.md` | Iterations showing label counts, how much of the map changed, tokens and reported cost, followed by class shares. |

### Project files and settings

DIRA keeps project state in the project's `dira/` folder:

- `config.toml` stores settings.
- `pipeline.py` holds the parts of your loop.
- `BRIEF.md` holds the labelers' brief, if you use one.
- `cache/` holds prepared imagery and cached data.
- `runs/<name>/` holds the labels and every job's transcript.

The assistant saves the settings with `setup`. Machine-wide defaults go in
`~/.config/dira/config.toml`.

```toml
[project]
imagery = ["data/s2/"]          # files, folders or patterns the datasets read
classes = ["crop", "other"]
labelers = 9                    # tasks labeled in parallel per iteration
max_iters = 5                   # the most iterations a run makes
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

A run stops when under 1% of the map changes three iterations in a row, when its samplers
pick nothing, or at `max_iters`. An existing run keeps the settings it was created with: give a
new run its own `name`. `[advanced]` overrides loop settings such as `timeout_s` and `eps`.

## Customize DIRA

Your assistant writes each part of the loop for your task in `dira/pipeline.py`. The
`dira://contracts` resource is the reference for each part, and [examples/](examples/README.md)
has datasets, an encoder, a trainer and samplers, such as a VLM judge, to read or copy.

## Security

DIRA runs your coding CLI unattended, many jobs at once. Each job gets only DIRA's tools and
the CLI's web search, with no shell and no file edits. Agents still read briefs, notes and web
pages, and a web fetch can reveal a site's coordinates or the brief's text, so do not use DIRA
on imagery or briefs that must stay private. DIRA runs `dira/pipeline.py` as Python and run
folders hold pickled models, so open only briefs, pipelines and runs you trust.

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
