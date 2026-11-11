"""A Sentinel-2 L2A GeoTIFF or stack: named bands, reflectance from 0 to 1, true color."""

from dira import Pipeline
from dira_examples.datasets.sentinel import Sentinel2
from dira_examples.encoders.pixels import PixelStatsEncoder
from dira_examples.samplers.judge import JudgeSampler
from dira_examples.samplers.uncertainty import UncertaintySampler
from dira_examples.trainers import RandomForestTrainer


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = Sentinel2(cfg.image, cache_dir=cfg.cache_dir)
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        datasets=[data],
        encoder=PixelStatsEncoder(data, pixel_m=p.get("unit_m")),  # also the labeled square
        trainer=RandomForestTrainer(),
        samplers=[JudgeSampler(), UncertaintySampler()],
    )
