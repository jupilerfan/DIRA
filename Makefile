.PHONY: help lint format typecheck test security verify requirements
.DEFAULT_GOAL := help
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

PACKAGE = dira
CHECK_PATHS = $(PACKAGE) tests e2e examples scripts
REQUIREMENTS = uv export --frozen --no-dev --no-hashes --format requirements-txt
NOTICES = uv run python scripts/third_party_notices.py

help: ## list available commands
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z_-]+:.*## / {printf "%-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

lint: ## check style, license headers, and that uv.lock, requirements.txt and notices agree
	uv run ruff check $(CHECK_PATHS)
	uv run ruff format --check $(CHECK_PATHS)
	! grep -n 'https://' uv.lock | grep -vE '"https://(pypi\.org/simple|files\.pythonhosted\.org/packages/)'
	! git ls-files --cached --others --exclude-standard '*.py' | xargs grep -L 'Copyright (c) Microsoft Corporation' | grep .
	$(REQUIREMENTS) | diff -q - requirements.txt
	$(NOTICES) | diff -q - THIRD_PARTY_NOTICES.md

requirements: ## write requirements.txt and THIRD_PARTY_NOTICES.md from uv.lock
	$(REQUIREMENTS) > requirements.txt
	$(NOTICES) > THIRD_PARTY_NOTICES.md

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
