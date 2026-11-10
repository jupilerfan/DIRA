# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The contract between the loop and a user's pipeline: `Pipeline` composes the `Dataset`s the
agents read, the `Encoder` that sets the map's pixels and describes them, the `Trainer` that
learns the map and the `Sampler`s that pick where to label next. Without an encoder and trainer
a run makes no map and only labels what its samplers pick, such as given places with
`dira.samplers.Sites`."""

from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dira.annotator import Annotator, Classify
from dira.dataset import PLACE_DECIMALS, Dataset, place  # noqa: F401  (re-exported)
from dira.layout import Layout
from dira.samplers import Sampler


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
    every window of the layout by default. Return fewer to keep iterations fast on a large map,
    e.g. a fresh random set each iteration. Samplers pick from what the iteration mapped.

    PyTorch must never load in the main DIRA process (its OpenMP clashes with scikit-learn's):
    run such an encoder as a `python -m ...` command that writes a `.npy` file, and serve the
    windows from that file, memory-mapped.
    """

    layout: Layout

    @abstractmethod
    def encode(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray: ...

    def windows(self, iteration: int, rng: np.random.Generator) -> list[tuple[int, int, int, int]]:
        """(row0, col0, rows, cols) of the windows to map this iteration: every one."""
        return self.layout.windows()


class Trainer(ABC):
    """
    Provide `fit(X, y, w) -> model`. The model must provide `predict_proba(X) -> (n, k)`, returning
    one probability per sample and class.

    The `y` array contains consecutive class codes from 0 to k-1 for the classes present in this
    fit. The `w` array contains one weight per sample: the class-balance weight multiplied by the
    labeler's confidence.

    To use a scikit-learn classifier, return `clf.fit(X, y, sample_weight=w)` from `fit`.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Any: ...


@dataclass
class Pipeline:
    name: str
    classes: list[str]
    datasets: list[Dataset]  # what `read` serves; the first is the pipeline's own imagery
    encoder: Encoder | None = None  # with the trainer, or neither: a run that only labels
    trainer: Trainer | None = None
    samplers: list[Sampler] = field(default_factory=list)  # asked in order; picks fill the batch
    colors: list[str] = field(default_factory=list)
    annotator: Annotator = field(default_factory=Classify)  # what a labeler makes of its task
    # the side of the square a labeler labels, in meters, the same for every dataset; None (set
    # to the encoder's map pixel width on init) needs an encoder
    unit_m: float = None  # ty: ignore[invalid-assignment]

    def __post_init__(self):
        if (self.encoder is None) != (self.trainer is None):
            raise ValueError("set both an encoder and a trainer, or neither to only label")
        if not self.samplers:
            raise ValueError("nothing to label: give samplers, e.g. dira.samplers.Sites(points)")
        if self.unit_m is None:
            if self.encoder is None:
                raise ValueError("give unit_m, the side of the labeled square: there is no encoder")
            self.unit_m = self.encoder.layout.pixel_m
        self.unit_m = float(self.unit_m)
        if not self.unit_m > 0:
            raise ValueError(f"unit_m must be more than 0: {self.unit_m}")

    @property
    def makes_map(self) -> bool:
        return self.trainer is not None

    def codes(self) -> dict[str, int]:
        """Lower-cased class names to the class code an answer is stored as."""
        return {c.lower(): i for i, c in enumerate(self.classes)}

    @property
    def dataset(self) -> Dataset:
        """The pipeline's own imagery: the region and views come from it."""
        return self.datasets[0]


def read_json(path: Path, default=None):
    """The JSON object in `path`, or `default` when the file is missing."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write_atomic(path: Path, text: str) -> None:
    tmp = part_path(path)
    tmp.write_text(text)
    os.replace(tmp, path)


def part_path(path: Path) -> Path:
    """A temp name beside `path` for a large file written then `os.replace`d into place; the
    process and thread ids keep concurrent writers apart."""
    return path.with_name(f"{path.stem}.{os.getpid()}-{threading.get_ident()}.part{path.suffix}")


def evict_oldest(files, budget: float) -> int:
    """Delete the files read longest ago until the rest fit `budget` bytes; `files` holds
    (mtime, size, path). Returns the bytes left."""
    total = sum(f[1] for f in files)
    if total <= budget:
        return total
    for _, size, path in sorted(files, key=lambda f: f[0]):
        if total <= budget:
            break
        Path(path).unlink(missing_ok=True)  # an open handle keeps reading the unlinked file
        total -= size
    return total
