# Contributing

Thanks for helping with DIRA! This guide gets you from a fresh clone to a merged pull request.

## Set up

You need Python 3.12, 3.13 or 3.14 and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/microsoft/DIRA.git && cd DIRA
uv sync       # install DIRA and the dev tools
make verify   # Ruff, ty, pytest, Bandit and pip-audit
```

Run `make help` to see each check on its own.

### On a laptop that blocks PyPI

Many company laptops block downloads from PyPI, and `uv sync` fails with "Failed to download".
Install through your company's approved PyPI mirror instead:

```sh
UV_DEFAULT_INDEX=<your mirror>/simple uv sync
git checkout uv.lock    # uv rewrote it to point at the mirror; never commit that
export UV_NO_SYNC=1     # keep `uv run` from trying PyPI again
make verify
```

Run the first two lines again when `uv.lock` changes on `main`.

## How the code fits together

The [README](README.md) explains what DIRA does. Here is where to start reading:

| Area | Files |
|---|---|
| Contracts users implement | `dira/core.py` (Encoder, Trainer, Pipeline), `dira/dataset.py`, `dira/samplers/__init__.py`, `dira/annotator.py` |
| What the coding assistant calls | `dira/mcp_server.py` (MCP tools), `dira/cli.py` (the same steps as commands) |
| The loop | `dira/loop.py` runs label, train and sample; `dira/runctl.py` starts and stops runs |
| Labeling | `dira/label.py`, `dira/agents/` (one runner per CLI, the tool server labelers use, prompts) |
| What labelers see | `dira/read.py`, `dira/chips.py`, `dira/render.py`, `dira/quadtree.py` |
| Training and the map | `dira/train.py`, `dira/domain.py`, `dira/layout.py`, `dira/predict.py`, `dira/export.py` |
| Picking the next tasks | `dira/sample.py`, `dira/stop.py` |
| Run state | `dira/project.py`, `dira/memory.py` (labels, notes, tasks), `dira/config.py` |
| Reports | `dira/summary.py`, `dira/diagnostics.py` |
| Example parts | `examples/` (copied by users, not installed) |
| Tests | `tests/`; `tests/fixtures/fake_cli.py` stands in for every coding CLI |

## Try your change on a real run

Tests use fake CLIs. If you change labeling, the loop or the MCP tools, also try a real run.

Point your coding CLI at your checkout instead of an installed `dira`:

```sh
claude mcp remove --scope user dira   # if you registered the installed tool
claude mcp add --scope user dira -e PYTHONPATH=/path/to/DIRA/examples -- /path/to/DIRA/.venv/bin/dira serve
```

Use `copilot mcp add` or `codex mcp add` the same way. Then ask your assistant to map some
imagery.

For a quick run from the shell, use the synthetic demo world. Two labelers for two iterations
take about two minutes and cost little. DIRA uses the CLI set in `~/.config/dira/config.toml`
or the first one it finds.

```sh
mkdir -p ~/dira-demo && cd ~/dira-demo
export PYTHONPATH=/path/to/DIRA/examples
BIN=/path/to/DIRA/.venv/bin
$BIN/python -c "from dira_examples.demo import make_world, write_project; write_project('dira', make_world('demo.tif'), labelers=2, max_iters=2)"
$BIN/dira check
$BIN/dira run
$BIN/dira status --wait   # reports each iteration; repeat until "done"
ls dira/out/demo/         # map.tif, labels.geojson, report.md, diagnostics.html
```

### End-to-end cases on real imagery

`e2e/` runs the whole loop on a fixed box of real imagery and scores the map against truth the
labelers never see. `chesapeake` maps a 2 km box of 1 m NAIP into 5 land-cover classes; `cdl` maps
a 5 km box of Sentinel-2 composites over Iowa into corn, soybean and other. Each run fetches its
own data from the research team's staged cases, so it needs the blob folder and a read SAS:

```sh
export DIRA_E2E_BLOB=<staged cases folder URL> DIRA_E2E_SAS=<read SAS>
.venv/bin/python -m e2e.run chesapeake                  # Copilot, Sonnet 5.5 at medium effort
.venv/bin/python -m e2e.run cdl --fake                  # the tests' fake CLI: free, checks plumbing
```

Each run has 12 labelers for 3 iterations, takes about 2 minutes, and writes
`e2e-out/<case>-<seed>/report/`: `summary.md` (labeling accuracy, map F1, latency, jobs, tool
calls, errors), `<case>-map.png` and `<case>-overlay.png`. It exits 1 when the run crashes, a job
fails, an output is missing or the loop runs over `--budget-s`. With the default settings (`REFERENCE`),
it also exits 1 when labeling accuracy or map macro-F1 falls under the case's `floors` in
`e2e/cases.py`, the mean minus 3 standard deviations of 6 reference runs. Any other setting, such as
`--seed`, `--labelers` or `--model`, turns the floors off.

The `E2E` workflow runs both cases on every pull request, and both are required checks on `main`.
It shows `summary.md` with both images in the job summary and uploads the report and the run's
logs as artifacts. Pull requests from forks, drafts and Dependabot skip it, since they get no
secrets.

## Pull requests

- **Keep each PR small, one idea per PR.** Small PRs get reviewed and merged quickly.
- **Start design changes to the core contracts or the loop with an issue** or a draft PR with a
  Before/After sketch, so we agree on the direction before you write much code. After that, it's a
  normal review.
- **CI checks every PR in about two minutes:** Ruff, ty, tests, Bandit and pip-audit on Python
  3.12. After merge, `main` is checked on Python 3.12, 3.13 and 3.14.
- **Don't edit `CHANGELOG.md`.** Fill in "What users will notice" in the PR template instead.
  Maintainers write the changelog when they release.
- **Changing dependencies?** Edit `pyproject.toml` and run `uv lock`. If your machine can't reach
  PyPI, say so in the PR and a maintainer will relock. `uv.lock` must point at public PyPI only.

What every PR needs:

- `make verify` passes. Don't make a check pass by weakening or skipping it.
- Bug fixes and behavior users can see come with a test. The whole suite stays under 30 seconds.
- Tests never call a real coding CLI. Use the fakes in `tests/fixtures/`.
- New source files start with the Microsoft copyright and MIT license header the other files use.

How we review and merge:

- **One approval is enough, from anyone on the team.** When you open a PR, assign a suitable
  reviewer.
- **Approve when the PR is good to go, even with small comments.** The author fixes them and
  merges without another round.
- **The author merges once the PR is approved and CI is green.** Or turn on auto-merge, and the PR
  merges on its own when both happen.
- **Keep `main` green.** If a merge breaks something, revert it first and fix it after.

## Issues

Search the [issues](https://github.com/microsoft/DIRA/issues) first, then file a new one with the
steps to reproduce, what you expected, and what happened. Report security vulnerabilities as
[SECURITY.md](SECURITY.md) describes, not in a public issue.

## Contributor License Agreement

Most contributions require you to agree to a Contributor License Agreement (CLA) declaring that
you have the right to, and actually do, grant us the rights to use your contribution. For details,
visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the
instructions provided by the bot. You will only need to do this once across all repos using our
CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.
