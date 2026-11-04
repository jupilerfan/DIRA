"""One GeoTIFF, labeled only at the sites that `[project] sites` lists as [lon, lat]: no
encoder or trainer, and the `Sites` sampler as the only one, so the run makes no map and stops
once the sites are labeled."""

from dira import Pipeline
from dira.samplers import Sites
from dira_examples.raster import RasterDataset


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(
        cfg.image,
        unit_m=p.get("unit_m"),
        tile_m=p.get("tile_m"),
        times=p.get("times"),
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
        samplers=[Sites([(lon, lat) for lon, lat in p["sites"]])],
    )
