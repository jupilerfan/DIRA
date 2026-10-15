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
    exec(compile(src, str(path), "exec"), mod.__dict__)  # nosec B102
    return mod


def load_pipeline(cfg: Config, path: Path | None = None) -> Pipeline:
    path = path or cfg.pipeline_path
    require(path)
    mod = import_module(path)
    build = getattr(mod, "build", None)
    if build is None:
        raise AttributeError(f"{path} defines no build(cfg)")
    pipeline = build(cfg)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"{path}: build(cfg) returned {type(pipeline).__name__}, not a Pipeline")
    return pipeline
