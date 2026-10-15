# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Sentinel-2 L2A and Sentinel-1 RTC stacks: what the bands mean, in physical units."""

from __future__ import annotations

import numpy as np

from dira_examples.raster import RasterDataset

S2 = {
    "b01": "coastal aerosol 443 nm (60 m)",
    "b02": "blue 490 nm",
    "b03": "green 560 nm",
    "b04": "red 665 nm",
    "b05": "red edge 705 nm (20 m)",
    "b06": "red edge 740 nm (20 m)",
    "b07": "red edge 783 nm (20 m)",
    "b08": "NIR 842 nm",
    "b8a": "narrow NIR 865 nm (20 m)",
    "b09": "water vapour 945 nm (60 m)",
    "b11": "SWIR 1610 nm (20 m)",
    "b12": "SWIR 2190 nm (20 m)",
    "scl": "scene classification codes (not scaled)",
}
S2_REFLECTANCE = tuple(b for b in S2 if b != "scl")


class Sentinel2(RasterDataset):
    """Sentinel-2 L2A surface reflectance: uint16 DN / 10000 -> 0..1, 0 no data. Assumes the
    stack builder removed the processing-baseline 04.00 offset; else subclass with
    `offset = -0.1`."""

    name = "sentinel2"
    all_bands = S2
    aliases = {f"b{i}": f"b0{i}" for i in range(1, 10)} | {
        "blue": "b02",
        "green": "b03",
        "red": "b04",
        "nir": "b08",
        "swir1": "b11",
        "swir2": "b12",
    }
    true_color = ("b04", "b03", "b02")
    stretch = (0.0, 0.3)
    scale = dict.fromkeys(S2_REFLECTANCE, 1e-4)
    nodata = 0
    blurb = "Sentinel-2 L2A surface reflectance (0 to 1), 10 m."


class Sentinel1(RasterDataset):
    """Sentinel-1 RTC: linear gamma0 backscatter shown in dB; values <= 0 are no data. Grayscale
    VV by default; `true_color = ("vv", "vh", "vv")` is the usual false colour."""

    name = "sentinel1"
    all_bands = {
        "vv": "VV backscatter, dB",
        "vh": "VH backscatter, dB",
        "hh": "HH backscatter, dB",
        "hv": "HV backscatter, dB",
    }
    aliases = {"gamma0_vv": "vv", "gamma0_vh": "vh", "sigma0_vv": "vv", "sigma0_vh": "vh"}
    stretch = (-25.0, 0.0)
    blurb = (
        "Sentinel-1 RTC backscatter in dB (VV, VH), 10 m: water and smooth ground dark, "
        "built-up and rough surfaces bright."
    )

    def planes(self, arr: np.ndarray) -> np.ndarray:
        out = super().planes(arr)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.log10(out, out=out)
        out *= 10.0
        out[~np.isfinite(out)] = np.nan
        return out
