"""One GeoTIFF, labeled only at the sites that `[project] sites` lists as [lon, lat]: no
encoder or trainer, and the `Sites` sampler as the only one, so the run makes no map and stops
once the sites are labeled."""

from dira import Pipeline
from dira.samplers import Sites
from dira_examples.raster import RasterDataset, map_px_for


def build(cfg) -> Pipeline:
    p = cfg["project"]
    data = RasterDataset(
        cfg.image,
        time_labels=p.get("time_labels"),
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
        # the labeled square, in whole input pixels near unit_m (None: one)
        unit_m=map_px_for(data.res, p.get("unit_m")) * data.res,
    )
