# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Built-in source datasets: `RasterDataset` subclasses that declare what a sensor's bands mean.
`REGISTRY` maps the `[project] dataset` key to the class; `detect` names the classes that know
a file's bands."""

from __future__ import annotations

import re
from collections.abc import Sequence

from dira_examples.datasets.landsat import Landsat4, Landsat5, Landsat7, Landsat8, Landsat9
from dira_examples.datasets.sentinel import Sentinel1, Sentinel2
from dira_examples.raster import RasterDataset, canonical, slugs

REGISTRY: dict[str, type[RasterDataset]] = {
    c.name: c for c in (Sentinel2, Sentinel1, Landsat8, Landsat9, Landsat7, Landsat5, Landsat4)
}


def detect(bands: Sequence[str | None], tags: dict | None = None) -> list[str]:
    """Registry keys of the classes that know every one of the file's band names (per time
    step, as `inspect` resolves them), best first: one a `platform` or `constellation` tag names,
    then registry order. Empty when nothing matches."""
    if not any(bands):
        return []
    names = slugs(bands)
    hits = []
    for key, cls in REGISTRY.items():
        try:
            canonical(names, names, cls, given=True)
        except ValueError:
            continue
        hits.append(key)
    t = tags or {}
    hint = re.sub(r"[^a-z0-9]", "", str(t.get("platform") or t.get("constellation") or "").lower())
    return sorted(hits, key=lambda k: k != hint)


__all__ = [
    "REGISTRY",
    "detect",
    "Landsat4",
    "Landsat5",
    "Landsat7",
    "Landsat8",
    "Landsat9",
    "Sentinel1",
    "Sentinel2",
]
