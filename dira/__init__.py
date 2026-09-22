# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""DIRA: Distributed Imagery Reasoning Agents. Map one GeoTIFF from zero labels.

The public API a `dira/pipeline.py` composes: `Pipeline`, the `Dataset` contract and its raster
implementations, the encoders and the trainer. Heavy imports (scikit-learn, rasterio) load on
first use so the per-job unit server starts fast.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from dira.core import Encoder, Model, Pipeline, Trainer
from dira.dataset import IO_LOCK, Dataset

if TYPE_CHECKING:
    from dira.encoders.dinov2 import DinoV2Encoder  # noqa: F401
    from dira.encoders.external import SubprocessEncoder  # noqa: F401
    from dira.encoders.pixels import PixelStatsEncoder  # noqa: F401
    from dira.grid import GridDataset  # noqa: F401
    from dira.raster import RasterDataset  # noqa: F401
    from dira.samplers import SampleContext, Sampler, UncertaintySampler  # noqa: F401
    from dira.samplers.diversity import DiversitySampler  # noqa: F401
    from dira.trainers import RandomForestTrainer  # noqa: F401

__version__ = "0.1.0"
_LAZY = {
    "GridDataset": "dira.grid",
    "RasterDataset": "dira.raster",
    "PixelStatsEncoder": "dira.encoders.pixels",
    "SubprocessEncoder": "dira.encoders.external",
    "DinoV2Encoder": "dira.encoders.dinov2",
    "RandomForestTrainer": "dira.trainers",
    "Sampler": "dira.samplers",
    "SampleContext": "dira.samplers",
    "UncertaintySampler": "dira.samplers",
    "DiversitySampler": "dira.samplers.diversity",
}
__all__ = ["Pipeline", "Dataset", "Encoder", "IO_LOCK", "Model", "Trainer", *_LAZY]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'dira' has no attribute {name!r}")
