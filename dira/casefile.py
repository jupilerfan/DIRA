# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Create and load dira/case.py, which connects the components in a user's `Case`.

`setup` creates the file from a template, `check` validates it, and every run process loads it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from dira.config import Config
from dira.core import Case

TEMPLATE = '''"""Connect the imagery, encoder, trainer, and site selection for this case.

Edit this file to customize the project, then run `dira check` to validate it.
`cfg` contains the settings from dira/config.toml as a dira.config.Config object.
"""

from dira import Case, RandomForestTrainer, RasterDataset, UncertaintyOracle, {encoder_cls}


def build(cfg) -> Case:
    p = cfg["project"]
    data = RasterDataset(
        cfg.image,
        unit_m=p.get("unit_m"),  # None: one pixel per unit
        cell_m=p.get("cell_m"),  # None: automatic
        times=p.get("times"),  # None: detect a "{{time}}_{{band}}" stack, else static
        bands=p.get("bands"),  # None: band names from the descriptions
        description=p.get("description", ""),
        stretch=p.get("stretch", "auto"),
        cache_dir=cfg.cache_dir,
    )
    return Case(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder={encoder},
        trainer=RandomForestTrainer(),
        oracle=UncertaintyOracle(),  # Fills each batch; `dira.DiversityOracle()` clusters instead.
    )
'''
ENCODERS = {
    "pixels": ("PixelStatsEncoder", "PixelStatsEncoder(data, cache_dir=cfg.cache_dir)"),
    "dinov2": ("DinoV2Encoder", "DinoV2Encoder(data, cache_dir=cfg.cache_dir)"),
}


def render(cfg: Config) -> str:
    cls, expr = ENCODERS[str(cfg.project.get("encoder", "pixels"))]
    return TEMPLATE.format(encoder_cls=cls, encoder=expr)


def write_template(cfg: Config, force: bool = False) -> bool:
    """Create dira/case.py from the template. Keep an existing file unless `force` is true."""
    if cfg.case_path.exists() and not force:
        return False
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    cfg.case_path.write_text(render(cfg))
    return True


def load_case(cfg: Config, path: Path | None = None) -> Case:
    path = path or cfg.case_path
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run setup first")
    spec = importlib.util.spec_from_file_location("dira_case", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dira_case"] = mod
    spec.loader.exec_module(mod)
    build = getattr(mod, "build", None)
    if build is None:
        raise AttributeError(f"{path} defines no build(cfg)")
    case = build(cfg)
    if not isinstance(case, Case):
        raise TypeError(f"{path}: build(cfg) returned {type(case).__name__}, not a Case")
    return case
