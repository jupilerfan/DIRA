# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np

from dira.layout import Box, transformer

IO_LOCK = threading.RLock()
DATES = 'an ISO date ("2025-07-16") or an ISO interval of dates ("2025-07-16/2025-07-31")'


def span(label: str) -> tuple[date, date]:
    a, _, b = str(label).strip().partition("/")
    try:
        first, last = date.fromisoformat(a), date.fromisoformat(b or a)
    except ValueError:
        raise ValueError(f"{label!r} is not a date: give {DATES}") from None
    if last < first:
        raise ValueError(f"{label!r} ends before it starts")
    return first, last


def select(labels: Sequence[str], dates: Sequence[str] | str | None) -> list[int]:
    if dates is None:
        return list(range(len(labels))) or [0]
    if not labels:
        raise ValueError("this dataset has no dates; omit them")
    asked = [dates] if isinstance(dates, str) else list(dates)
    have = [span(t) for t in labels]
    out: set[int] = set()
    for q in asked:
        a, b = span(str(q))
        hit = [i for i, (s, e) in enumerate(have) if s <= b and a <= e]
        if not hit:
            raise ValueError(f"no image on {q}: the dates are {', '.join(labels)}")
        out |= set(hit)
    if not out:
        raise ValueError("give at least one date")
    return sorted(out)


class Dataset(ABC):
    """
    A dataset declares the imagery and reads a `Box(crs, bounds)`. It need not expose one
    source CRS or grid: a read can combine several sources in different projections.

    Declare:

    - `description`: the first sentence agents read about the imagery.
    - `bands: dict[str, str]`: band names and what each measures, in the order `read` returns
      them. Labelers learn a band's meaning only from this, so give the wavelength or quantity
      and its unit, e.g. `"red 665 nm, reflectance 0-1"`.
    - Optional: `name` (the `dataset` a read call names; the lower-case class name) and
      `color` (the bands of the default image: three for RGB, one for gray; empty shows the
      first band in gray). Images stretch each view to its 2..98 percentiles, one range for all
      its dates.

    Implement:

    - `read(box, bands=None, dates=None, *, width=None, height=None) -> (data, labels)`:
      `data` is float32 `(T, len(bands), H, W)`, NaN where data is missing, and `labels` holds
      one date label for each of the T steps it read: an ISO date `"2025-07-16"` or an ISO
      interval `"2025-07-16/2025-07-31"` for a composite, or `""` for static data (T = 1).
      `bands` names the bands to return, in that order (`None`: every band). `dates` lists
      days or ranges of days (`"2025-06-01/2025-08-31"`); return every step that overlaps one
      of them, and every step for `None`. `dira.dataset.select(labels, dates)` gives those
      steps' indices and raises the error an agent should read when nothing matches.
      Supply both `width` and `height` for an exact north-up output grid in `box.crs`,
      spanning `box.bounds`, with that many columns and rows. Reject just one dimension.
      Images request 448 pixels on the longest edge, or `[labeler] image_px` when set. Use
      windows, overviews or a bounded warp, never a full native-resolution array followed by
      resizing; read the overview level suited to the requested grid. Categorical bands must
      use category-preserving sampling, not averaging. Omit both dimensions for native samples
      inside the box: tables average them.
    - `dates() -> list[str]`: the date labels the dataset holds, oldest first; `[]` for
      static data (the default). The `read` tool offers dates and date statistics only when a
      dataset has some.

    DIRA does the rest. It evaluates formulas such as NDVI, asking `read` only for the bands
    they use, and checks for data only at the places it uses: one small read of the labeled
    square (`has_data`). A dataset can add methods of its own; DIRA does not call them.

    ```python
    import numpy as np
    from rasterio.transform import from_bounds
    from rasterio.warp import transform
    from dira import Dataset, Layout


    class Noise(Dataset):
        description = "Synthetic three-band noise, 10 m pixels, UTM zone 18N."
        bands = {"r": "red", "g": "green", "b": "blue"}
        color = ("r", "g", "b")
        crs = "EPSG:32618"
        bounds = (400000.0, 4299360.0, 400640.0, 4300000.0)

        def __init__(self):
            self.img = np.random.default_rng(0).random((3, 64, 64), dtype=np.float32)
            self.layout = Layout.over(self.crs, self.bounds, 10)

        def read(self, box, bands=None, dates=None, *, width=None, height=None):
            if (width is None) != (height is None):
                raise ValueError("give both width and height")
            if dates is not None:
                raise ValueError("Noise has no dates; omit them")
            west, _, _, north = self.bounds
            if width is None:
                aligned = box.crs == self.crs
                if aligned:
                    r, c, height, width = self.layout.centered_window(box.bounds)
                else:
                    r, c, r1, c1 = self.layout.span(box)
                    height, width = max(1, r1-r), max(1, c1-c)
                cols, rows = np.meshgrid(np.arange(c, c+width), np.arange(r, r+height))
                keep = (np.ones(rows.shape, bool) if aligned else
                        self.layout.in_region(box, (rows*64+cols).ravel()).reshape(rows.shape))
            else:
                if width < 1 or height < 1:
                    raise ValueError("width and height must be positive")
                rows, cols = np.indices((height, width))
                xs, ys = from_bounds(*box.bounds, width, height) * (cols+0.5, rows+0.5)
                if box.crs != self.crs:
                    xs, ys = transform(box.crs, self.crs, xs.ravel(), ys.ravel())
                cols = np.floor((np.asarray(xs)-west)/10).astype(int).reshape(height, width)
                rows = np.floor((north-np.asarray(ys))/10).astype(int).reshape(height, width)
                keep = np.ones((height, width), dtype=bool)
            keep &= (rows >= 0) & (rows < 64) & (cols >= 0) & (cols < 64)
            picks = [list(self.bands).index(b) for b in bands or self.bands]
            out = self.img[picks][:, rows.clip(0, 63), cols.clip(0, 63)].copy()
            out[:, ~keep] = np.nan
            return out[None], [""]
    ```

    Hold `dira.IO_LOCK` during each read of a raster file. MCP tool calls run on threads, and GDAL
    handles are not thread-safe.
    """

    description: str
    bands: dict[str, str]
    name: str
    color: tuple[str, ...] = ()

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if not hasattr(cls, "name"):
            cls.name = cls.__name__.lower()

    @abstractmethod
    def read(
        self,
        box: Box,
        bands: Sequence[str] | None = None,
        dates: Sequence[str] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[np.ndarray, list[str]]: ...

    def dates(self) -> list[str]:
        return []


def box_at(crs: Any, lon: float, lat: float, width_m: float) -> Box:
    x, y = transformer("EPSG:4326", crs).transform(float(lon), float(lat))
    half = float(width_m) / 2
    return Box(crs, (x - half, y - half, x + half, y + half))


def has_data(ds: Dataset, lon: float, lat: float, unit_m: float, crs: Any) -> bool:
    with IO_LOCK:
        arr, _ = ds.read(box_at(crs, lon, lat, unit_m), [next(iter(ds.bands))])
    return bool(np.isfinite(np.asarray(arr, dtype=np.float32)).any())


PLACE_DECIMALS = 7


def place(lon, lat) -> tuple[float, float]:
    return round(float(lon), PLACE_DECIMALS), round(float(lat), PLACE_DECIMALS)
