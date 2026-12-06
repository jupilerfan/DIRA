# Contributing

## Set up

You need Python 3.12, 3.13 or 3.14 and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/microsoft/DIRA.git && cd DIRA
uv sync       # install DIRA and the dev tools
make verify   # Ruff, ty, pytest, Bandit and pip-audit
```

Run `make help` to see each check on its own. Each target runs `tools/checks.py`, which needs only
Python, so you can also run the checks without make, for example on Windows:

```sh
uv run python tools/checks.py verify   # or lint, format, typecheck, test, security
```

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

### On Windows

Use PowerShell on Windows 11 x64, not WSL. Run `uv run python tools/checks.py verify` instead of
`make verify`, and set variables with `$env:NAME = "value"` instead of `export`.

## How the code fits together

Where to start reading:

| Area | Start with |
|---|---|
| What the coding assistant calls | `dira/mcp_server.py` (MCP tools), `dira/cli.py` (the same steps as commands) |
| Parts users write | `dira/core.py`, `dira/dataset.py`, `dira/samplers/__init__.py` |
| The loop | `dira/loop.py` (sample, label, train), `dira/label.py` and `dira/agents/` (labeler jobs), `dira/read.py` and `dira/labels.py` (the labelers' read and draw tools), `dira/train.py` |
| Runs and reports | `dira/run.py`, `dira/labels.py` (labels.parquet), `dira/runctl.py` (status), `dira/proc.py` (locks and processes on each OS), `dira/export.py` |
| Examples and tests | `examples/` (copied by users, not installed), `tests/` (`tests/fixtures/fake_cli.py` stands in for every coding CLI), `e2e/` |

## Try your change on a real run

Tests use fake CLIs. If you change labeling, the loop or the MCP tools, also try a real run.

Point your coding CLI at your checkout instead of an installed `dira`:

```sh
claude mcp remove --scope user dira   # if you registered the installed tool
claude mcp add --scope user dira -e PYTHONPATH=/path/to/DIRA/examples -- /path/to/DIRA/.venv/bin/dira serve
```

Use `copilot mcp add` or `codex mcp add` the same way. Then ask your assistant to map some
imagery.
### End-to-end cases on real imagery

`e2e/` runs the whole loop on a fixed box of real imagery and scores the map against truth the
labelers never see. `chesapeake` maps a 2 km box of 1 m NAIP into 5 land-cover classes; `cdl` maps
a 5 km box of Sentinel-2 composites over Iowa into corn, soybean and other. Each run fetches its
own data from the research team's staged cases, so it needs the blob folder and a read SAS:

```sh
export DIRA_E2E_BLOB=<staged cases folder URL> DIRA_E2E_SAS=<read SAS>
.venv/bin/python -m e2e.run chesapeake                  # Copilot, Haiku 5.5 at medium effort
.venv/bin/python -m e2e.run cdl --fake                  # the tests' fake CLI: free, checks plumbing
```

Each run has 12 labelers for 3 iterations, takes about 2 minutes, and writes
`e2e-out/<case>-<seed>/report/`: `summary.md` (labeling accuracy, map F1, latency, errors),
`summary.json` (also every job and tool call) and `<case>-overlay.png`. It fails when the run
crashes, a job fails, an output is missing, or, with the default settings, labeling accuracy or
map macro-F1 falls under the case's `floors` in `e2e/cases.py`.
## Pull requests

- **Keep each PR small, one idea per PR.** Small PRs get reviewed and merged quickly.
- **Start design changes to the core contracts or the loop with an issue** or a draft PR with a
  Before/After sketch, so we agree on the direction before you write much code. After that, it's a
  normal review.
- **CI checks every PR on Ubuntu and Windows with Python 3.12.** macOS 3.12 also runs for changes to
  `pyproject.toml`, `uv.lock`, `.github/workflows/`, `tools/`, `dira/proc.py`, `dira/runctl.py` or
  `dira/agents/runner.py`. To request macOS on another PR, add `ci:macos`, then push a new commit.
  Adding the label alone does not start CI. Pushes to `minimal-dira` check Ubuntu and Windows on
  Python 3.12, 3.13 and 3.14, plus macOS on 3.12. Pushes to `main`, weekly runs (Monday 04:00 UTC)
  and manual runs ("Run workflow" on any branch) check all three OSes on all three Python versions.
  Each check job runs `tools/checks.py verify`, then tests the installed wheel outside the checkout
  with `tools/wheel_smoke.py`. Run the e2e cases when you change labeling, the loop or the MCP
  tools.
- **Don't edit `CHANGELOG.md`.** Fill in "What users will notice" in the PR template instead.
  Maintainers write the changelog when they release.
- **Changing dependencies?** Edit `pyproject.toml`, run `uv lock`, then run `make requirements` to
  update `requirements.txt` and `THIRD_PARTY_NOTICES.md`. If your machine can't reach PyPI, say so
  in the PR and a maintainer will relock. `uv.lock` must point at public PyPI only.

Follow the rules in `AGENTS.md`, and start new source files with the Microsoft copyright and MIT
license header the other files use.

How we review and merge:

- **One approval is enough, from anyone on the team.** When you open a PR, assign a suitable
  reviewer.
- **Approve when the PR is good to go, even with small comments.** The author fixes them and
  merges without another round.
- **The author merges once the PR is approved and `make verify` passes.** Or turn on auto-merge, and the PR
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
