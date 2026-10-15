"""One GeoTIFF: the mean, spread and neighbour mean of each band, a random forest, the judge,
the reviews of disputed labels, and the least certain units."""

from dira import Pipeline
from dira_examples.encoders.pixels import PixelStatsEncoder
from dira_examples.raster import RasterDataset
from dira_examples.samplers.judge import JudgeSampler
from dira_examples.samplers.mistake import MistakeSampler
from dira_examples.samplers.uncertainty import UncertaintySampler
from dira_examples.trainers import RandomForestTrainer


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(
        cfg.image,
        unit_m=p.get("unit_m"),  # None: one pixel per unit
        tile_m=p.get("tile_m"),  # None: automatic
        times=p.get("times"),  # None: detect a "{time}_{band}" stack, else static
        bands=p.get("bands"),  # None: band names from the descriptions
        description=p.get("description", ""),
        stretch=p.get("stretch"),  # None: 2..98 percentiles
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        subclasses=dict(p.get("subclasses", {})),
        datasets=[data],
        encoder=PixelStatsEncoder(data, cache_dir=cfg.cache_dir),
        trainer=RandomForestTrainer(),
        samplers=[JudgeSampler(), MistakeSampler(), UncertaintySampler()],
    )
