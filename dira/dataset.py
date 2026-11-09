# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The `Dataset` contract: declare the bands, implement one read at a WGS84 point.

Every dataset reads a square around a longitude and latitude, so datasets need not share a grid:
a basemap, another period or another region read the same way. The pipeline's own imagery (the
first dataset) also says where the region lies: its `crs` and `bounds`. DIRA lays no grid over
it: places are WGS84 points, and imagery is looked for only at the places DIRA uses
(`has_data`). `dira.read` turns the declarations into the one `read` MCP tool the sub-agents
call; the agent picks a dataset by name.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np

# around every dataset read from the unit server's threads; reentrant, so a dataset's own `read`
# may take it as well (GDAL handles are not thread-safe)
IO_LOCK = threading.RLock()
DATES = 'an ISO date ("2025-07-16") or an ISO interval of dates ("2025-07-16/2025-07-31")'


def span(label: str) -> tuple[date, date]:
    """The first and last day of a time label: an ISO date or an ISO interval of dates."""
    a, _, b = str(label).strip().partition("/")
    try:
        first, last = date.fromisoformat(a), date.fromisoformat(b or a)
    except ValueError:
        raise ValueError(f"{label!r} is not a date: give {DATES}") from None
    if last < first:
        raise ValueError(f"{label!r} ends before it starts")
    return first, last


class Dataset(ABC):
    """
    A dataset declares the imagery and reads it around a WGS84 point, so datasets need not share a
    grid: a basemap, another period or another region read the same way. Every point is longitude
    first.

    Every dataset declares these attributes:

    - `description`: the first sentence agents read about the imagery.
    - `bands: dict[str, str]`: band names and what each measures, in the order `read` returns
      them. Labelers learn a band's meaning only from this, so give the wavelength or quantity
      and its unit, e.g. `"red 665 nm, reflectance 0-1"`.
    - `unit_m: float`: the side of the square a labeler labels, in meters, outlined in red at
      the center of its images.

    The pipeline's own imagery (the first dataset) also says where the region lies:

    - `crs`: its coordinate reference system, in meters.
    - `bounds: (west, south, east, north)`: the area to label and map, in `crs` units.

    Optional, with defaults: `name` (the `dataset` a read call names; the lower-case class name),
    `time_labels: list[str] | None` (the time axis, each an ISO date `"2025-07-16"` or an ISO
    interval `"2025-07-16/2025-07-31"` for a composite; when set, the `read` tool gains `period`,
    which takes dates and ranges of dates, and `stat`, and tables and images show every date
    unless the agent picks some),
    `true_color: tuple[str, str, str] | None` (bands of the default image; `None` shows the first
    band in grayscale), `stretch: (lo, hi) | None` (the fixed display range of true color; `None`
    stretches each image to its 2..98 percentiles), and `site_only: bool` (`True`: labelers
    read it only at their own site, e.g. a label map of another year).

    Implement one method:

    - `read(lon, lat, width_m, bands=None, time_indices=None, px=None)
      -> (T, len(bands), H, W) float32`: a square centered on the WGS84 point, `width_m` meters
      across, NaN where data is missing. `bands` names the bands to return, in that order
      (`None`: every band). `time_indices` holds 0-based indices into `time_labels` (`None`:
      every step; static data returns `T = 1`). `px` is the pixels per side of the result
      (`None`: the native resolution). Every image a labeler sees asks
      for `px` = 448, however wide, so serve wide squares from overviews; a dataset that cannot
      serve a width raises an error, which the labeler reads.

    DIRA does the rest. It evaluates formulas such as NDVI, asking `read` only for the bands they
    use, and checks for data only at the places it uses: one small read of the labeled square
    (`has_data`). A dataset can add methods of its own, such as the tiles it reads; DIRA does
    not call them.

    ```python
    import math

    import numpy as np
    from rasterio.warp import transform
    from dira import Dataset


    class Noise(Dataset):
        description = "Synthetic three-band noise, 10 m units, UTM zone 18N."
        bands = {"r": "red", "g": "green", "b": "blue"}
        unit_m = 10.0
        true_color = ("r", "g", "b")
        crs = "EPSG:32618"
        bounds = (400000.0, 4299360.0, 400640.0, 4300000.0)

        def __init__(self):
            self.img = np.random.default_rng(0).random((3, 64, 64), dtype=np.float32)

        def read(self, lon, lat, width_m, bands=None, time_indices=None, px=None):
            (x,), (y,) = transform("EPSG:4326", self.crs, [lon], [lat])
            west, _, _, north = self.bounds
            n = max(1, round(width_m / self.unit_m))  # pixels across
            col0 = math.floor((x - west) / self.unit_m - n / 2 + 0.5)
            row0 = math.floor((north - y) / self.unit_m - n / 2 + 0.5)
            img = self.img[[list(self.bands).index(b) for b in bands or self.bands]]
            out = np.full((len(img), n, n), np.nan, np.float32)
            r = slice(max(row0, 0), min(row0 + n, 64))
            c = slice(max(col0, 0), min(col0 + n, 64))
            out[:, r.start - row0 : r.stop - row0, c.start - col0 : c.stop - col0] = img[:, r, c]
            if px:  # nearest neighbour to px x px
                i = np.arange(px) * n // px
                out = out[:, i][:, :, i]
            return out[None]
    ```

    Hold `dira.IO_LOCK` during each read of a raster file. MCP tool calls run on threads, and GDAL
    handles are not thread-safe.
    """

    # ---- declare
    description: str  # one sentence the agent reads first: sensor, period, resolution, place
    bands: dict[str, str]  # band name -> short description, in the order `read` returns them
    unit_m: float  # side of the square the agent labels, averaged for numbers, outlined in red
    name: str  # the `dataset` a read call may name; the first class's lower-case name unless set
    time_labels: list[str] | None = (
        None  # the time axis, each an ISO date or interval; None: static
    )
    true_color: tuple[str, str, str] | None = None  # bands of the default image; None: first band
    stretch: tuple | None = None  # (lo, hi) of the true-color image; None: 2..98 percentiles
    # ---- the pipeline's own imagery says where the region lies; other datasets need not
    crs: Any = None  # the region's CRS, in meters
    bounds: tuple[float, float, float, float] | None = None  # west, south, east, north in `crs`
    site_only: bool = False  # True: `read` serves it at the labeler's own site only

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if not hasattr(cls, "name"):  # a subclass of a named dataset keeps that name
            cls.name = cls.__name__.lower()

    # ---- implement
    @abstractmethod
    def read(
        self,
        lon: float,
        lat: float,
        width_m: float,
        bands: Sequence[str] | None = None,
        time_indices: Sequence[int] | None = None,
        px: int | None = None,
    ) -> np.ndarray:
        """(T, len(bands), H, W) float32: a square `width_m` across, centered on the WGS84
        point, NaN where there is no data. `bands` names the bands to return, in that order (None:
        every band, in `bands` order); `time_indices` are indices into `time_labels` (None: every
        step; static data returns T = 1); `px` is the pixels per side (None: the native
        resolution)."""


def has_data(ds: Dataset, lon: float, lat: float) -> bool:
    """Whether `ds` holds data at the WGS84 place: one native read of its labeled square, first
    band only."""
    with IO_LOCK:
        arr = ds.read(float(lon), float(lat), float(ds.unit_m), [next(iter(ds.bands))], None)
    return bool(np.isfinite(np.asarray(arr, dtype=np.float32)).any())


PLACE_DECIMALS = 7  # about 1 cm: two places that match to this many decimals are one place


def place(lon, lat) -> tuple[float, float]:
    """The key of a WGS84 place."""
    return round(float(lon), PLACE_DECIMALS), round(float(lat), PLACE_DECIMALS)
