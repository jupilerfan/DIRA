# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from parts.chips import Chips
from parts.raster import RasterDataset
from parts.sentinel import Sentinel2
from parts.sites import Sites

from dira import Pipeline


def build(cfg) -> Pipeline:
    p, case = cfg["project"], cfg["case"]
    kind = Sentinel2 if "Sentinel-2" in p.get("description", "") else RasterDataset
    data = Chips(cfg.imagery, kind, description=p.get("description", ""), cache_dir=cfg.cache_dir)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        samplers=[Sites(cfg.path(case["sites"]))],
        unit_m=p["unit_m"],
        region=cfg.region,
    )
