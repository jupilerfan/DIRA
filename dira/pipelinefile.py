# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Create and load dira/pipeline.py, which connects the components in a user's `Pipeline`.

`setup` creates the file from a template, `check` validates it, and every run process loads it.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

from dira.config import CELL_KEYS, Config
from dira.core import Pipeline

# names a pipeline.py from before Oct 2026 may use, and what they are now
OLD_WORDS = {k: v for k, v in CELL_KEYS.items() if "_" in k} | {"encode_block": "encode_box"}
OLD_WORD = re.compile(r"\b(" + "|".join(OLD_WORDS) + r")\b")

TEMPLATE = '''"""Connect the imagery, encoder, trainer, and site selection for this pipeline.

Edit this file to customize the project, then run `dira check` to validate it.
`cfg` contains the settings from dira/config.toml as a dira.config.Config object.
"""

from dira import (
    JudgeSampler,
    MistakeSampler,
    Pipeline,
    RandomForestTrainer,
    UncertaintySampler,
    {dataset_cls},
    {encoder_cls},
)


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = {dataset_cls}(
        cfg.image,
        unit_m=p.get("unit_m"),  # None: one pixel per unit
        block_m=p.get("block_m"),  # None: automatic
        times=p.get("times"),  # None: detect a "{{time}}_{{band}}" stack, else static
        bands=p.get("bands"),  # None: band names from the descriptions
        description=p.get("description", ""),  # "": the dataset's own
        stretch=p.get("stretch"),  # None: the dataset's own, or 2..98 percentiles
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        subclasses=dict(p.get("subclasses", {{}})),  # answers stored as a class: {{other = [..]}}
        datasets=[data],
        encoder={encoder},
        trainer=RandomForestTrainer(),
        # In order, each filling what the ones before left; `dira.DiversitySampler()` clusters.
        samplers=[JudgeSampler(), MistakeSampler(), UncertaintySampler()],
    )
'''
TEMPLATE_TILED = '''"""Connect the imagery, encoder, trainer, and site selection for this pipeline.

The imagery is a folder of tiles: each iteration maps and samples only the blocks around labels.
Edit this file to customize the project, then run `dira check` to validate it.
"""

from dira import (
    FolderTiles,
    JudgeSampler,
    MistakeSampler,
    Pipeline,
    PixelStatsEncoder,
    RandomForestTrainer,
    TiledDataset,
    UncertaintySampler,
){source}


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = {dataset_cls}(
        FolderTiles(cfg.image),
        unit_m=p.get("unit_m"),  # None: one pixel per unit
        block_m=p.get("block_m"),  # None: automatic
        grid=p.get("grid"),  # the saved grid: unit ids never move
        times=p.get("times"),
        bands=p.get("bands"),
        description=p.get("description", ""),
        stretch=p.get("stretch"),
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        subclasses=dict(p.get("subclasses", {{}})),
        datasets=[data],
        encoder=PixelStatsEncoder(data),
        trainer=RandomForestTrainer(),
        samplers=[JudgeSampler(), MistakeSampler(), UncertaintySampler()],
    )
'''
TILED_SOURCE = '''
from dira import {base}


class {base}Tiles(TiledDataset, {base}):
    """{base} bands, read tile by tile."""'''
ENCODERS = {
    "pixels": ("PixelStatsEncoder", "PixelStatsEncoder(data, cache_dir=cfg.cache_dir)"),
}  # `render` raises KeyError for another `[project] encoder`


def dataset_class(name: str | None) -> str:
    """The class `[project] dataset` names: a built-in source, or `RasterDataset` for none."""
    if not name:
        return "RasterDataset"
    from dira import datasets

    if name not in datasets.REGISTRY:
        raise ValueError(f"dataset must be one of {list(datasets.REGISTRY)}, not {name!r}")
    return datasets.REGISTRY[name].__name__


def render(cfg: Config) -> str:
    from dira.tiles import tiled

    if tiled(cfg.image):
        if str(cfg.project.get("encoder", "pixels")) != "pixels":
            raise ValueError("a folder of tiles takes the pixels encoder (per-tile encoding)")
        name = cfg.project.get("dataset")
        if not name:
            return TEMPLATE_TILED.format(dataset_cls="TiledDataset", source="")
        base = dataset_class(name)
        source = TILED_SOURCE.format(base=base)
        return TEMPLATE_TILED.format(dataset_cls=f"{base}Tiles", source=source)
    cls, expr = ENCODERS[str(cfg.project.get("encoder", "pixels"))]
    data = dataset_class(cfg.project.get("dataset"))
    return TEMPLATE.format(dataset_cls=data, encoder_cls=cls, encoder=expr)


def require(path: Path) -> None:
    """`path` must exist; a project or run that still has the old `case.py` says how to fix it."""
    if path.exists():
        return
    if path.with_name("case.py").exists():
        raise FileNotFoundError(f"{path.parent}/case.py is now {path.name}: rename it")
    raise FileNotFoundError(f"{path} is missing: run setup first")


def write_template(cfg: Config, force: bool = False) -> bool:
    """Create dira/pipeline.py from the template. Keep an existing file unless `force` is true,
    and never write one beside an old `case.py`."""
    if cfg.pipeline_path.exists() and not force:
        return False
    if cfg.pipeline_path.with_name("case.py").exists() and not force:
        require(cfg.pipeline_path)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    cfg.pipeline_path.write_text(render(cfg))
    return True


def import_module(path: Path):
    """pipeline.py as the module `dira_pipeline`, the name its classes pickle under."""
    spec = importlib.util.spec_from_file_location("dira_pipeline", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dira_pipeline"] = mod
    src = OLD_WORD.sub(lambda m: OLD_WORDS[m[0]], path.read_text())  # one from before blocks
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
