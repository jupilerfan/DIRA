"""A folder of GeoTIFF tiles on one pixel lattice (tiles/{id}/s2.tif): each iteration maps and
samples whole tiles, and features are encoded and cached tile by tile."""

from dira import Pipeline
from dira_examples.datasets.sentinel import Sentinel2
from dira_examples.encoders.pixels import PixelStatsEncoder
from dira_examples.samplers.judge import JudgeSampler
from dira_examples.samplers.uncertainty import UncertaintySampler
from dira_examples.tiles import FolderTiles, TiledDataset
from dira_examples.trainers import RandomForestTrainer


class Sentinel2Tiles(TiledDataset, Sentinel2):
    """Sentinel-2 bands, read tile by tile."""


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = Sentinel2Tiles(
        FolderTiles(cfg.image),
        unit_m=p.get("unit_m"),
        grid=p.get("grid"),  # the saved grid: unit ids never move between runs
        cache_dir=cfg.cache_dir,
    )
    return Pipeline(
        name=cfg.name,
        classes=list(p["classes"]),
        datasets=[data],
        encoder=PixelStatsEncoder(data),
        trainer=RandomForestTrainer(),
        samplers=[JudgeSampler(), UncertaintySampler()],
    )
