# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Landsat Collection 2 Level-2 stacks with sensor-neutral band names, so one expression works
on every Landsat; each class maps its sensor's SR_B* numbering."""

from __future__ import annotations

from dira_examples.raster import RasterDataset

BANDS = {
    "coastal": "coastal aerosol 443 nm",
    "blue": "blue 480 nm",
    "green": "green 560 nm",
    "red": "red 655 nm",
    "nir": "NIR 865 nm",
    "swir1": "SWIR 1610 nm",
    "swir2": "SWIR 2200 nm",
    "thermal": "surface temperature, kelvin (100 m)",
    "qa_pixel": "QA_PIXEL bitmask: bit 3 cloud, bit 4 shadow (not scaled)",
}
REFLECTIVE = ("coastal", "blue", "green", "red", "nir", "swir1", "swir2")
OLI = {
    "sr_b1": "coastal",
    "sr_b2": "blue",
    "sr_b3": "green",
    "sr_b4": "red",
    "sr_b5": "nir",
    "sr_b6": "swir1",
    "sr_b7": "swir2",
    "st_b10": "thermal",
}
TM = {
    "sr_b1": "blue",
    "sr_b2": "green",
    "sr_b3": "red",
    "sr_b4": "nir",
    "sr_b5": "swir1",
    "sr_b7": "swir2",
    "st_b6": "thermal",
}


class Landsat(RasterDataset):
    """Reflectance 0.0000275 * DN - 0.2, temperature 0.00341802 * DN + 149 K, QA_PIXEL as is."""

    all_bands = BANDS
    aliases = OLI
    true_color = ("red", "green", "blue")
    stretch = (0.0, 0.3)
    scale = dict.fromkeys(REFLECTIVE, 0.0000275) | {"thermal": 0.00341802}
    offset = dict.fromkeys(REFLECTIVE, -0.2) | {"thermal": 149.0}
    nodata = 0


class Landsat8(Landsat):
    name = "landsat8"
    blurb = "Landsat 8 OLI/TIRS Collection 2 Level-2 surface reflectance (0 to 1), 30 m."


class Landsat9(Landsat8):
    name = "landsat9"
    blurb = "Landsat 9 OLI-2/TIRS-2 Collection 2 Level-2 surface reflectance (0 to 1), 30 m."


class Landsat7(Landsat):
    name = "landsat7"
    aliases = TM
    blurb = "Landsat 7 ETM+ Collection 2 Level-2 surface reflectance (0 to 1), 30 m."


class Landsat5(Landsat7):  # TM numbering, like Landsat 7
    name = "landsat5"
    blurb = "Landsat 5 TM Collection 2 Level-2 surface reflectance (0 to 1), 30 m."


class Landsat4(Landsat7):
    name = "landsat4"
    blurb = "Landsat 4 TM Collection 2 Level-2 surface reflectance (0 to 1), 30 m."
