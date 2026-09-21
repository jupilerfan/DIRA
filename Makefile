.PHONY: help lint format typecheck test security verify paper experiments
.DEFAULT_GOAL := help
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

PACKAGE = dira
CHECK_PATHS = $(PACKAGE) tests

help: ## list available commands
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z_-]+:.*## / {printf "%-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

lint: ## check style and formatting
	uv run ruff check $(CHECK_PATHS)
	uv run ruff format --check $(CHECK_PATHS)

format: ## apply safe formatting fixes
	uv run ruff check --fix $(CHECK_PATHS)
	uv run ruff format $(CHECK_PATHS)

typecheck: ## check types in the package and tests
	uv run ty check $(CHECK_PATHS)

test: ## run tests without skipping entire features
	uv run pytest

security: ## check source code and installed dependencies for known security issues
	uv run bandit -q -c pyproject.toml -r $(PACKAGE)
	uv export --frozen --no-emit-project --format requirements-txt | uv run pip-audit --strict --require-hashes --disable-pip -r /dev/stdin

verify: lint typecheck test security ## run all checks before handing over changes

paper: ## build paper/main.pdf and check its exhibits
	$(MAKE) -C paper
	$(MAKE) -C paper check

experiments: ## run the experiments project's checks (its own uv environment)
	$(MAKE) -C experiments verify
