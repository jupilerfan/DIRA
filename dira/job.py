# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from dira.render import OUT_PX
from dira.view import View, pick_square

if TYPE_CHECKING:
    from dira.core import Pipeline
    from dira.dataset import Dataset
    from dira.samplers import Pick

NO_VIEW = "no view yet: give lon, lat and buffer, or view"


@dataclass(eq=False)
class Job:
    pipeline: Pipeline
    pick: Pick | None
    name: str = ""
    iteration: int = 0
    committed: pd.DataFrame | None = None
    own: Path | None = None
    images_left: int | None = None
    image_px: int = OUT_PX
    view: View | None = None
    data: Dataset | None = None
    exprs: tuple[str, ...] | None = None
    dates: list[str] | None = None
    square: Any = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        self.data = self.data or self.pipeline.dataset
        if self.pick is not None:
            crs, p = self.crs, self.pick
            self.view = View.at(crs, p.lon, p.lat, 2 * float(p.buffer or 0), self.image_px)
            self.square = pick_square(p.lon, p.lat, self.unit_m, crs)

    @property
    def crs(self):
        return self.pipeline.region.crs

    @property
    def unit_m(self) -> float:
        return self.pipeline.unit_m

    def current(self) -> View:
        if self.view is None:
            raise ValueError(NO_VIEW)
        return self.view
