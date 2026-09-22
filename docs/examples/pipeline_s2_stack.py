# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A Sentinel-2 biweekly stack quantized to uint8 as the dataset: planes run biweek by biweek,
band by band, named "{biweek}_{band}", with reflectance stored as (q - 1) / 254 and 0 for no
data, and a JSON tag `qc` with each biweek's quality. Copy this file to dira/pipeline.py.

Band names, units, true color, stretch, the stack layout, the per-date table with the `qc`
columns, `stat`, `period` and `expression` all come from `dira.Sentinel2`. This class only
undoes the quantization; a standard uint16 stack needs no subclass at all.
"""

from __future__ import annotations

import numpy as np

from dira import Pipeline, PixelStatsEncoder, RandomForestTrainer, Sentinel2, UncertaintySampler

QUANT_STEPS = 254


class S2Stack(Sentinel2):
    def planes(self, arr: np.ndarray) -> np.ndarray:
        out = (arr.astype(np.float32) - 1.0) / QUANT_STEPS
        out[arr == 0] = np.nan
        return out


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = S2Stack(
        cfg.image,
        unit_m=p.get("unit_m"),  # None: one 10 m pixel per unit
        cell_m=p.get("cell_m"),
        times=p.get("times"),  # None: the "{biweek}_{band}" descriptions or tags
        bands=p.get("bands"),
        description=p.get("description", ""),
        stretch=p.get("stretch"),
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir),
        trainer=RandomForestTrainer(),
        sampler=UncertaintySampler(),
    )
