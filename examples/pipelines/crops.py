# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from parts.sentinel import Sentinel2
from parts.tessera import TesseraEncoder
from parts.trainers import RandomForestTrainer
from parts.uncertainty import UncertaintySampler

from dira import Pipeline

HINT = (
    "Outline the field that holds your pick with a polygon. "
    "Then outline any other field in view whose class you are sure of. "
    "Every pixel inside a polygon gets its label."
)


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = Sentinel2(cfg.image, description=p.get("description", ""), cache_dir=cfg.cache_dir)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        encoder=TesseraEncoder(cfg.path(cfg["case"]["features"])),
        region=cfg.region,
        trainer=RandomForestTrainer(p["classes"]),
        samplers=[UncertaintySampler(HINT)],
    )
