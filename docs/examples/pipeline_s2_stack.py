# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A Sentinel-2 biweekly stack as the dataset: one GeoTIFF whose planes run biweek by biweek,
band by band, uint8 reflectance quantized as (q - 1) / 254 * 10000 with 0 for no data, band
descriptions "{biweek}_{band}", and a JSON tag `qc` with each biweek's quality, for example
{"2023_bw06": {"n_scenes": 3, "valid_frac": 0.98}, ...}. Copy this file to dira/pipeline.py.

The stack layout, the per-date table, `stat`, `period` and `expression` come from
`dira.RasterDataset`. This class adds the scaling and takes each biweek's share and scene
count from the `qc` tag, so the clearest biweek is the default view.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cached_property

import numpy as np

from dira import Pipeline, PixelStatsEncoder, RandomForestTrainer, RasterDataset, UncertaintySampler

QUANT_STEPS = 254
REFLECTANCE_SPAN = 10000.0
TRUE_COLOR = ("b04", "b03", "b02")
STRETCH = (0.0, 3000.0)


class S2Stack(RasterDataset):
    name = "sentinel2"

    def planes(self, arr: np.ndarray) -> np.ndarray:
        out = (arr.astype(np.float32) - 1.0) / QUANT_STEPS * REFLECTANCE_SPAN
        out[arr == 0] = np.nan
        return out

    @cached_property
    def qc(self) -> dict:
        return json.loads(self.src.tags().get("qc", "{}"))

    def _tagged(self, key: str) -> list | None:
        vals = [self.qc.get(t, {}).get(key) for t in self.times or []]
        return None if not vals or any(v is None for v in vals) else vals

    def step_shares(self) -> Sequence[float]:
        return self._tagged("valid_frac") or super().step_shares()

    def quality(self, unit: int) -> dict[str, list] | None:
        cols = super().quality(unit)
        scenes = self._tagged("n_scenes")
        if cols is not None and scenes is not None:
            cols = {"scenes": [int(s) for s in scenes]} | cols
        return cols


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = S2Stack(
        cfg.image,
        unit_m=p.get("unit_m"),  # None: one 10 m pixel per unit
        cell_m=p.get("cell_m"),
        times=p.get("times"),  # None: the "{biweek}_{band}" descriptions or tags
        bands=p.get("bands"),
        true_color=TRUE_COLOR,
        stretch=p.get("stretch", STRETCH),
        description=p.get("description", "Sentinel-2 biweekly composites, reflectance x 10000."),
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
