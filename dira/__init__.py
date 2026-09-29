# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""DIRA: Distributed Imagery Reasoning Agents. Map one GeoTIFF from zero labels.

The public API a `dira/pipeline.py` composes: `Pipeline`, the `Dataset` contract, `RasterDataset`
and the built-in sources (`Sentinel2`, `Sentinel1`, `Landsat8`, ...), the encoders, the
trainer and the samplers. Heavy imports (scikit-learn, rasterio) load on first use so the per-job
unit server starts fast.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from dira.core import Encoder, Model, Pipeline, Trainer
from dira.dataset import IO_LOCK, Dataset

if TYPE_CHECKING:
    from dira.datasets.landsat import Landsat4, Landsat5, Landsat7, Landsat8, Landsat9  # noqa: F401
    from dira.datasets.sentinel import Sentinel1, Sentinel2  # noqa: F401
    from dira.datasets.sow import (  # noqa: F401
        SowDEM,
        SowDEMTiles,
        SowSentinel1,
        SowSentinel1Tiles,
        SowSentinel2,
        SowSentinel2Tiles,
    )
    from dira.encoders.dinov2 import DinoV2Encoder  # noqa: F401
    from dira.encoders.external import SubprocessEncoder  # noqa: F401
    from dira.encoders.pixels import PixelStatsEncoder  # noqa: F401
    from dira.encoders.stack import StackEncoder  # noqa: F401
    from dira.raster import RasterDataset  # noqa: F401
    from dira.samplers import Pick, SampleContext, Sampler, UncertaintySampler  # noqa: F401
    from dira.samplers.diversity import DiversitySampler  # noqa: F401
    from dira.samplers.judge import JudgeSampler  # noqa: F401
    from dira.samplers.mistake import MistakeSampler  # noqa: F401
    from dira.tiles import FolderTiles, TiledDataset  # noqa: F401
    from dira.trainers import RandomForestTrainer  # noqa: F401

__version__ = "0.1.0"
_LAZY = {
    "RasterDataset": "dira.raster",
    "Sentinel2": "dira.datasets.sentinel",
    "Sentinel1": "dira.datasets.sentinel",
    "SowSentinel2": "dira.datasets.sow",
    "SowSentinel1": "dira.datasets.sow",
    "SowDEM": "dira.datasets.sow",
    "Landsat8": "dira.datasets.landsat",
    "Landsat9": "dira.datasets.landsat",
    "Landsat7": "dira.datasets.landsat",
    "Landsat5": "dira.datasets.landsat",
    "Landsat4": "dira.datasets.landsat",
    "PixelStatsEncoder": "dira.encoders.pixels",
    "StackEncoder": "dira.encoders.stack",
    "TiledDataset": "dira.tiles",
    "FolderTiles": "dira.tiles",
    "SowSentinel2Tiles": "dira.datasets.sow",
    "SowSentinel1Tiles": "dira.datasets.sow",
    "SowDEMTiles": "dira.datasets.sow",
    "SubprocessEncoder": "dira.encoders.external",
    "DinoV2Encoder": "dira.encoders.dinov2",
    "RandomForestTrainer": "dira.trainers",
    "Sampler": "dira.samplers",
    "SampleContext": "dira.samplers",
    "Pick": "dira.samplers",
    "UncertaintySampler": "dira.samplers",
    "DiversitySampler": "dira.samplers.diversity",
    "JudgeSampler": "dira.samplers.judge",
    "MistakeSampler": "dira.samplers.mistake",
}
__all__ = ["Pipeline", "Dataset", "Encoder", "IO_LOCK", "Model", "Trainer", *_LAZY]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'dira' has no attribute {name!r}")
