# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from dira_examples.encoders.pixels import PixelStatsEncoder
from dira_examples.raster import RasterDataset
from dira_examples.samplers.disagreement import DisagreementSampler
from dira_examples.samplers.judge import JudgeSampler
from dira_examples.samplers.uncertainty import UncertaintySampler
from dira_examples.trainers import RandomForestTrainer

from dira import Pipeline


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(
        cfg.image,
        time_labels=p.get("time_labels"),
        bands=p.get("bands"),
        description=p.get("description", ""),
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder=PixelStatsEncoder(data, pixel_m=p.get("unit_m")),
        region=cfg.region,
        trainer=RandomForestTrainer(p["classes"]),
        samplers=[JudgeSampler(), DisagreementSampler(), UncertaintySampler()],
    )
