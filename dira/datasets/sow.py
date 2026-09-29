# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stacks made by sentinel-cli (`sow`), mosaicked to one GeoTIFF per sensor: Sentinel-2 and
Sentinel-1 quantized to uint8 (0 no data), the Copernicus DEM as int16. Planes are named
"{window}_{band}", which `inspect` reads as the stack layout."""

from __future__ import annotations

from dira.datasets.sentinel import S2, S2_REFLECTANCE, Sentinel1, Sentinel2
from dira.raster import RasterDataset
from dira.tiles import TiledDataset

STEPS = 254  # q in 1..255 maps linearly onto the sensor's range; 0 is no data
S1_LO, S1_SPAN = -30.0, 35.0  # dB


class SowSentinel2(Sentinel2):
    """Reflectance = (q - 1) / 254."""

    name = "sow_sentinel2"
    scale = dict.fromkeys(S2_REFLECTANCE, 1.0 / STEPS)
    offset = dict.fromkeys(S2_REFLECTANCE, -1.0 / STEPS)
    all_bands = S2


class SowSentinel1(RasterDataset):
    """Backscatter in dB = (q - 1) / 254 * 35 - 30, already logarithmic."""

    name = "sow_sentinel1"
    all_bands = Sentinel1.all_bands
    aliases = Sentinel1.aliases
    true_color = ("vv", "vh", "vv")
    stretch = (-25.0, 0.0)
    scale = S1_SPAN / STEPS
    offset = S1_LO - S1_SPAN / STEPS
    nodata = 0
    blurb = Sentinel1.blurb


class SowDEM(RasterDataset):
    """Copernicus GLO-30 elevation (m) and slope (degrees) on the stack's 10 m grid."""

    name = "sow_dem"
    all_bands = {"elevation": "elevation above sea level, m", "slope": "terrain slope, degrees"}
    aliases = {"static_elevation": "elevation", "static_slope": "slope"}
    true_color = ("elevation", "elevation", "elevation")
    nodata = -32768
    blurb = "Copernicus DEM elevation (m) and slope (degrees), resampled to 10 m."


class SowSentinel2Tiles(TiledDataset, SowSentinel2):
    """`SowSentinel2` read straight from sow's cells, for areas too large for one mosaic."""


class SowSentinel1Tiles(TiledDataset, SowSentinel1):
    pass


class SowDEMTiles(TiledDataset, SowDEM):
    pass


TILED = {
    "sow_sentinel2": SowSentinel2Tiles,
    "sow_sentinel1": SowSentinel1Tiles,
    "sow_dem": SowDEMTiles,
}
