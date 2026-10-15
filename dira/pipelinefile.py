# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Load dira/pipeline.py, which connects the parts of the user's `Pipeline`: `check` tests
it, and every run process loads it."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

from dira.config import OLD_KEYS, Config
from dira.core import Pipeline

# names a pipeline.py from before Oct 2026 may use, and what they are now
OLD_WORDS = {k: v for k, v in OLD_KEYS.items() if "_" in k} | {"encode_block": "encode_box"}
OLD_WORD = re.compile(r"\b(" + "|".join(OLD_WORDS) + r")\b")
# what a pipeline.py written before Oct 2026 imports from `dira` that is now in examples/
MOVED = re.compile(
    r"Dataset|Tiles|Sentinel|Landsat|Encoder|Trainer|Sampler|dira\.(raster|tiles|datasets|"
    r"encoders|trainers|samplers\.(judge|mistake|uncertainty|diversity))"
)


def require(path: Path) -> None:
    """`path` must exist; a project or run that still has the old `case.py` says how to fix it."""
    if path.exists():
        return
    if path.with_name("case.py").exists():
        raise FileNotFoundError(f"{path.parent}/case.py is now {path.name}: rename it")
    raise FileNotFoundError(f"{path} is missing: write it (see dira://contracts)")


def import_module(path: Path):
    """pipeline.py as the module `dira_pipeline`, the name its classes pickle under."""
    spec = importlib.util.spec_from_file_location("dira_pipeline", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dira_pipeline"] = mod
    src = OLD_WORD.sub(lambda m: OLD_WORDS[m[0]], path.read_text())  # one from before tiles
    try:
        exec(compile(src, str(path), "exec"), mod.__dict__)  # nosec B102
    except ImportError as exc:
        if MOVED.search(str(exc)):
            raise ImportError(
                f"{path} imports a part DIRA shipped before Oct 2026 ({exc}). The parts are in "
                "the DIRA repository's examples/dira_examples now: copy the ones you use next to "
                "the pipeline and import them from there. A saved run keeps its own copy of "
                "pipeline.py in dira/runs/<name>/: change the imports there too."
            ) from exc
        raise
    return mod


def load_pipeline(cfg: Config, path: Path | None = None) -> Pipeline:
    path = path or cfg.pipeline_path
    require(path)
    mod = import_module(path)
    build = getattr(mod, "build", None)
    if build is None:
        raise AttributeError(f"{path} defines no build(cfg)")
    try:
        pipeline = build(cfg)
    except TypeError as exc:
        if "'sampler'" not in str(exc):
            raise
        raise TypeError(
            f"{path}: Pipeline(sampler=...) is gone since Oct 2026; pass the whole list, "
            "samplers=[...]"
        ) from exc
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"{path}: build(cfg) returned {type(pipeline).__name__}, not a Pipeline")
    return pipeline
