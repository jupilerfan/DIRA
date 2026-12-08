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
| Examples and tests | `examples/` (copied by users, not installed), `tests/` (`tests/fixtures/fake_cli.py` stands in for every coding CLI) |

## Try your change on a real run

Tests use fake CLIs. If you change labeling, the loop or the MCP tools, also try a real run.

Point your coding CLI at your checkout instead of an installed `dira`:

```sh
claude mcp remove --scope user dira   # if you registered the installed tool
claude mcp add --scope user dira -e PYTHONPATH=/path/to/DIRA/examples -- /path/to/DIRA/.venv/bin/dira serve
```

Use `copilot mcp add` or `codex mcp add` the same way. Then ask your assistant to map some
imagery.

### The paper examples

`examples/run.py` runs one use case of the DIRA paper on real imagery, in light mode, and reports
its score next to the paper's. See [examples/README.md](examples/README.md).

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
  with `tools/wheel_smoke.py`. Run an example when you change labeling, the loop or the MCP
  tools.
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
