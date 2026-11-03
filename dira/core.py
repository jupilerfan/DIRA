# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The contract between the loop and a user's pipeline: `Pipeline` composes the `Dataset`s the
agents read, the `Encoder` that turns units into features, the `Trainer` that learns the map and
the `Sampler`s that pick where to label next. Without an encoder and trainer a run makes no map
and only labels: its `sites`, then whatever its samplers pick."""

from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dira.dataset import Dataset
from dira.samplers import Sampler


class Encoder(ABC):
    """
    Provide `encode_all()`, which returns a `float32` array of shape `(n_units, d)`: one row per
    unit and one column per feature. NaN values are allowed; training replaces them with median
    values.

    The array can be a `numpy.memmap`, read from disk. PyTorch must never load in the main DIRA
    process (its OpenMP clashes with scikit-learn's): run such an encoder as a `python -m ...`
    command that writes a `.npy` file, and memory-map that file.
    """

    @abstractmethod
    def encode_all(self) -> np.ndarray: ...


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
    sites: list[tuple[float, float]] = field(default_factory=list)  # WGS84 (lon, lat), first

    def __post_init__(self):
        self.sites = [(float(lon), float(lat)) for lon, lat in self.sites]
        if (self.encoder is None) != (self.trainer is None):
            raise ValueError("set both an encoder and a trainer, or neither to only label")
        if not self.sites and not self.samplers:
            raise ValueError("nothing to label: give sites or samplers")

    @property
    def makes_map(self) -> bool:
        return self.trainer is not None

    def codes(self) -> dict[str, int]:
        """Lower-cased class names to the class code an answer is stored as."""
        return {c.lower(): i for i, c in enumerate(self.classes)}

    @property
    def dataset(self) -> Dataset:
        """The pipeline's own imagery: geometry, tiles, views and the film come from it."""
        return self.datasets[0]

    @property
    def unit_xy(self) -> np.ndarray | None:
        return self.dataset.unit_xy

    @property
    def unit_m(self) -> float:
        return self.dataset.unit_m

    @property
    def n_units(self) -> int:
        return self.dataset.n_units

    def xy(self) -> np.ndarray:
        if self.unit_xy is None:
            raise ValueError(f"pipeline {self.name} has no unit_xy")
        return self.unit_xy

    def site_units(self) -> list[int]:
        units = [self.dataset.unit_of(lon, lat) for lon, lat in self.sites]
        units = [u for u in dict.fromkeys(units) if u is not None]
        return [u for u, ok in zip(units, self.dataset.valid_at(units)) if ok]

    def site(self, unit: int, map_class=None, unc=None) -> dict:
        """A task's site fields: tile and coordinates, plus the map's class and uncertainty at
        the unit when a map is given."""
        ll = self.dataset.lonlat(int(unit))
        meta = {
            "tile": str(self.dataset.tile_of([int(unit)])[0]),
            "lon": None if ll is None else round(ll[0], 5),
            "lat": None if ll is None else round(ll[1], 5),
        }
        if map_class is not None and unc is not None and map_class[unit] >= 0:
            meta["predicted"] = self.classes[int(map_class[unit])]
            meta["uncertainty"] = round(float(unc[unit]), 3)
        return meta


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
