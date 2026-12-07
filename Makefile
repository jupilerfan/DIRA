.PHONY: help lint requirements format typecheck test security verify
.DEFAULT_GOAL := help

# Each target runs `uv run python tools/checks.py <target>`, which also works without make
CHECKS = uv run python tools/checks.py

help:
	$(CHECKS) --help

lint requirements format typecheck test security verify:
	$(CHECKS) $@
