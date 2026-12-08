# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from parts.pixels import PixelStatsEncoder
from parts.raster import RasterDataset
from parts.trainers import RandomForestTrainer
from parts.uncertainty import UncertaintySampler

from dira import Pipeline

HINT = (
    "Outline the building or the patch of one class that holds your pick with a polygon. "
    "Then outline any other building in view. Every pixel inside a polygon gets its label."
)


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(cfg.image, description=p.get("description", ""), cache_dir=cfg.cache_dir)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder=PixelStatsEncoder(data, pixel_m=p["unit_m"]),
        region=cfg.region,
        trainer=RandomForestTrainer(p["classes"]),
        samplers=[UncertaintySampler(HINT)],
    )
