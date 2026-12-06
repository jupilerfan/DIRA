# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dira.dataset import Dataset
from dira.layout import Box, Layout
from dira.samplers import Sampler

DEFAULT_COLORS = [
    "#1f77b4",
    "#2ca02c",
    "#bcbd22",
    "#8c564b",
    "#7f7f7f",
    "#e377c2",
    "#17becf",
    "#ff7f0e",
    "#9467bd",
    "#d62728",
]


class Encoder(ABC):
    """
    The encoder sets the map's pixels and describes each one with features: one map pixel is one
    row of features, so the map is as fine as the encoder's rows (one input pixel, a model's
    patch, a whole image).

    Declare `layout`, a `dira.Layout`: the map's CRS, the affine transform of its top-left
    corner and pixel size, and its height and width in pixels. `Layout.over(crs, bounds,
    pixel_m)` makes square pixels over the region.

    Provide `encode(row0, col0, rows, cols)`, which returns a `float32` array of shape
    `(rows * cols, d)`: the features of one window of map pixels, row by row, computed from the
    window plus whatever margin the encoder reads itself. NaN values are allowed; training
    replaces them with median values. A pixel whose features are all NaN has no imagery: it gets
    no class. The loop encodes windows of up to 256 x 256 pixels, each once per run, and a 1 x 1
    window at a label that lies outside them.

    Optionally override `windows(iteration, rng)`: the windows an iteration encodes and predicts,
    every window of the layout by default. DIRA maps only the ones that hold part of the run's
    region, and leaves pixels outside the region empty. Return fewer to keep iterations fast on a
    large map, e.g. a fresh random set each iteration. Samplers pick from what the iteration
    mapped.

    PyTorch must never load in the main DIRA process (its OpenMP clashes with scikit-learn's):
    run such an encoder as a `python -m ...` command that writes a `.npy` file, and serve the
    windows from that file, memory-mapped.
    """

    layout: Layout

    @abstractmethod
    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray: ...

    def windows(self, iteration: int, rng: np.random.Generator) -> list[tuple[int, int, int, int]]:
        return self.layout.windows()


class Trainer(ABC):
    """
    Provide `fit(labels, encoder) -> model`. The model must provide `predict_proba(F) -> (n, k)`
    for rows `F` of the encoder's features, `(n, d)`: one probability per row and class, with one
    column for each class in `Pipeline.classes` order, also for classes the labels do not have
    yet.

    `labels` is a pandas DataFrame of every label so far, oldest first, one row per shape:
    `geometry` (a shapely Point or Polygon in WGS84 lon/lat), `label` (the class name),
    `code` (its index in `Pipeline.classes`), `note`, `attributes` (a JSON object), `job`
    and `iteration`. A place can hold several labels; decide which count, for example the
    newest. Turning labels into training rows is the Trainer's own code: a point can stand for
    the map pixel under it, a polygon for the pixels inside it, a sample of them, or one row.
    Weight the rows, or not, as the task needs.

    `encoder` is the pipeline's encoder: `encoder.layout.pixels(lon, lat)` gives the flat map
    pixel of each place (-1 off the map), `divmod(flat, encoder.layout.width)` its row and column,
    and `encoder.encode(row0, col0, rows, cols)` the features of a window. The loop fits once per
    iteration, after it encodes the windows it maps, and pickles the model into the run: define
    its class at module level.
    """

    @abstractmethod
    def fit(self, labels: Any, encoder: Encoder) -> Any: ...


@dataclass
class Pipeline:
    name: str
    classes: list[str]
    datasets: list[Dataset]
    encoder: Encoder | None = None
    trainer: Trainer | None = None
    samplers: list[Sampler] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    unit_m: float = None  # ty: ignore[invalid-assignment]
    region: Box = None  # ty: ignore[invalid-assignment]

    def __post_init__(self):
        if (self.encoder is None) != (self.trainer is None):
            raise ValueError("set both an encoder and a trainer, or neither to only label")
        if not self.classes or (self.makes_map and len(self.classes) < 2):
            raise ValueError("give at least one class, or at least two classes for a map")
        if not self.samplers:
            raise ValueError("nothing to label: give samplers, e.g. a dira.Sampler of your own")
        if self.unit_m is None:
            if self.encoder is None:
                raise ValueError("give unit_m, the side of the labeled square: there is no encoder")
            self.unit_m = self.encoder.layout.pixel_m
        self.unit_m = float(self.unit_m)
        if not self.unit_m > 0:
            raise ValueError(f"unit_m must be more than 0: {self.unit_m}")
        if not isinstance(self.region, Box):
            raise ValueError("give region as a Box(crs, bounds): the area to label and map")
        self.region.require_meters()
        if not self.datasets:
            raise ValueError("give at least one dataset")

    @property
    def makes_map(self) -> bool:
        return self.trainer is not None

    def codes(self) -> dict[str, int]:
        return {c.lower(): i for i, c in enumerate(self.classes)}

    @property
    def dataset(self) -> Dataset:
        return self.datasets[0]


def colors_for(classes: list[str], colors: list[str] | None) -> list[str]:
    cols = colors if colors and len(colors) >= len(classes) else DEFAULT_COLORS
    return [cols[i % len(cols)] for i in range(len(classes))]


def palette(classes: list[str], colors: list[str] | None) -> np.ndarray:
    from PIL import ImageColor

    return np.array([ImageColor.getrgb(c) for c in colors_for(classes, colors)], dtype=np.uint8)


def read_json(path: Path, default=None):
    path = Path(path)
    return json.loads(_settled(path.read_text, "utf-8")) if path.exists() else default


def write_atomic(path: Path, text: str) -> None:
    tmp = part_path(path)
    tmp.write_text(text, encoding="utf-8")
    _settled(os.replace, tmp, path)


def _settled(fn, *args):
    # Windows refuses to open a file another process is replacing, and to replace an open one
    for delay in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        try:
            return fn(*args)
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(delay)
    return fn(*args)


def part_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.{os.getpid()}-{threading.get_ident()}.part{path.suffix}")
