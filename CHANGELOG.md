# Changelog

All notable changes to DIRA are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Labelers and the judge can search and fetch the web through their CLI (Claude Code, Codex,
  Copilot CLI), on by default; `[ablation] web = false` turns it off. Runs created before this
  stay off the web.
- `read(at=[lat, lon])` reads any dataset at another place, the same way as at the site, e.g. to
  compare with a place whose class is known; `[ablation] at = false` turns it off. Runs created
  before this read only at their site.

### Changed

- Mistake review never deletes a label. `review_mistake` takes `correct` or `defend` (was `drop`
  or `defend`): a correction's answer replaces the label, and an unknown or unchanged answer keeps
  it. A defended review no longer labels a feature-space lookalike of the model's class; its job
  labels the fill sampler's next unlabeled site (the uncertainty sampler by default). The label
  summary reports `corrected` and `refilled` instead of `dropped` and `lookalikes`.
- `Dataset.window(unit, width_m, times)` is now `Dataset.read(lon, lat, width_m, times)`, a read
  around a WGS84 point, and `default_times` and `quality` take `(lon, lat)`. Only the pipeline's
  own imagery declares a grid; a secondary dataset declares `description`, `bands` and `unit_m`
  and reads at the point, so it no longer has to share the primary grid.
- `check` reports `read_s` instead of `window_s`.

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
