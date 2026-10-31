# Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Issues

Search the existing [issues](https://github.com/microsoft/DIRA/issues) first, then file a new one
with the steps to reproduce, what you expected, and what happened. Report security
vulnerabilities as described in [SECURITY.md](SECURITY.md), not in a public issue.

## Development

DIRA needs Python 3.12, 3.13 or 3.14 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync       # install the package and the dev tools
make verify   # Ruff, ty, pytest, Bandit, and pip-audit
```

Run `make help` to list the individual checks. Before you open a pull request:

- `make verify` passes. Do not make a check pass by weakening or skipping it.
- Bug fixes and user-visible behavior come with a test. The full suite finishes in under 30
  seconds.
- Tests never call a real coding CLI. `tests/fixtures/fake_cli.py` stands in for all three
  supported CLIs.
- New source files start with the Microsoft copyright and MIT license header used in the
  existing files.
- Changes that users will notice get a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).
- `uv.lock` resolves from public PyPI only. `make lint` fails if it points at any other index.
