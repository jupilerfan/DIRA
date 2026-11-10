"""One GeoTIFF: the mean, spread and neighbour mean of each band, a random forest, the judge,
the labels the map disputes, and the least certain units."""

from dira import Pipeline
from dira_examples.encoders.pixels import PixelStatsEncoder
from dira_examples.raster import RasterDataset
from dira_examples.samplers.judge import JudgeSampler
from dira_examples.samplers.disagreement import DisagreementSampler
from dira_examples.samplers.uncertainty import UncertaintySampler
from dira_examples.trainers import RandomForestTrainer


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(
        cfg.image,
        time_labels=p.get("time_labels"),  # None: detect a "{time}_{band}" stack, else static
        bands=p.get("bands"),  # None: band names from the descriptions
        description=p.get("description", ""),
        stretch=p.get("stretch"),  # None: 2..98 percentiles
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        colors=list(p.get("colors", [])),
        datasets=[data],
        # map pixels of whole input pixels near unit_m (None: one), also the labeled square
        encoder=PixelStatsEncoder(data, pixel_m=p.get("unit_m")),
        trainer=RandomForestTrainer(),
        samplers=[JudgeSampler(), DisagreementSampler(), UncertaintySampler()],
    )
