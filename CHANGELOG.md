# Changelog

All notable changes to DIRA are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Labelers and the judge can search and fetch the web through their CLI (Claude Code, Codex,
  Copilot CLI), on by default; `[ablation] web = false` turns it off. Runs created before this
  stay off the web.

## [0.1.0] - Unreleased

First public release.

### Added

- MCP server (`dira serve`) with six tools: `inspect`, `setup`, `run`, `status`, `check`, and
  `stop`. It works in Claude Code, GitHub Copilot CLI, and Codex.
- The mapping loop: VLM labelers label units in parallel, a random forest learns a map from their
  labels, and the judge, mistake, and uncertainty samplers pick where to label next. No starting
  labels are needed.
- Datasets: one GeoTIFF, multi-date stacks, the built-in Sentinel-2, Sentinel-1, and Landsat
  sources, and tiled areas too large for one file.
- Outputs: the labels, the class map as a COG, a diagnostics report, and a model bundle that
  `python -m dira.predict` applies to new tiles.
- `dira/pipeline.py` to replace the dataset, encoder, trainer, or samplers.
