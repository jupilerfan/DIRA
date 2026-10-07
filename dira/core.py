# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The contract between the loop and a user's pipeline: `Pipeline` composes the `Dataset`s the
agents read, the `Encoder` that turns units into features, the `Trainer` that learns the map and
the `Sampler`s that pick where to label next."""

from __future__ import annotations

import json
import os
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from dira.config import renamed
from dira.dataset import Dataset
from dira.samplers import Sampler, default_samplers


class Encoder(Protocol):
    def encode_all(self) -> np.ndarray:
        """Features for every unit, shape (n_units, d), float32, NaN allowed."""
        ...


class Model(Protocol):
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class Trainer(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Model:
        """y holds contiguous class codes 0..k-1 present in this fit."""
        ...


class Practice(Protocol):
    """Places of another period whose class is known, where an unsure labeler practices: it
    reads one with `imagery`, answers, and sees the class (`dira.practice`)."""

    imagery: Dataset  # what `read` serves at a practice place: the period the classes describe
    period: str  # how the labeler hears that period, e.g. "2024"

    def find_place(
        self, classes: list[str], rng: np.random.Generator, avoid: tuple[float, float]
    ) -> tuple[float, float, str]:
        """A WGS84 (lon, lat) whose class is one of `classes` (answer names, lower case), far
        enough from the point `avoid` (the labeler's site) not to share its field, and that
        class."""
        ...


@dataclass
class Pipeline:
    name: str
    classes: list[str]
    datasets: list[Dataset]  # what `read` serves; the first is the pipeline's own imagery
    encoder: Encoder
    trainer: Trainer
    colors: list[str] = field(default_factory=list)
    # asked in order after each training step; their picks fill the batch
    samplers: list[Sampler] = field(default_factory=default_samplers)
    sampler: InitVar[Sampler | None] = None  # the fill alone: replaces the last default sampler
    # answers a labeler may give instead of a class, stored as that class: {"other": ["water"]}
    subclasses: dict[str, list[str]] = field(default_factory=dict)
    # places of another period with known classes, for the `practice` tool; None: no practice
    practice: Practice | None = None

    def __post_init__(self, sampler: Sampler | None) -> None:
        if sampler is not None:
            self.samplers[-1] = sampler

    def codes(self) -> dict[str, int]:
        """Lower-cased class and subclass names to the class code an answer is stored as."""
        out = {c.lower(): i for i, c in enumerate(self.classes)}
        for parent, subs in self.subclasses.items():
            out.update({s.lower(): self.classes.index(parent) for s in subs})
        return out

    @property
    def dataset(self) -> Dataset:
        """The pipeline's own imagery: geometry, block views and the film come from it."""
        return self.datasets[0]

    @property
    def unit_block(self) -> np.ndarray:
        return self.dataset.unit_block

    @property
    def unit_xy(self) -> np.ndarray | None:
        return self.dataset.unit_xy

    @property
    def unit_m(self) -> float:
        return self.dataset.unit_m

    @property
    def n_units(self) -> int:
        return self.dataset.n_units

    @property
    def block_ids(self) -> list[int]:
        if self.dataset.tiled:
            raise ValueError("a tiled grid has no list of every block: use the run's domain")
        return list(range(self.dataset.n_blocks))

    def units_in(self, blocks) -> np.ndarray:
        return self.dataset.units_in(blocks)

    def xy(self) -> np.ndarray:
        if self.unit_xy is None:
            raise ValueError(f"pipeline {self.name} has no unit_xy")
        return self.unit_xy

    def site(self, unit: int, map_class=None, unc=None) -> dict:
        """A task's site fields: block and coordinates, plus the map's class and uncertainty at
        the unit when a map is given."""
        ll = self.dataset.lonlat(int(unit))
        meta = {
            "block": int(self.unit_block[unit]),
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
    return renamed(json.loads(path.read_text())) if path.exists() else default


def write_atomic(path: Path, text: str) -> None:
    tmp = part_path(path)
    tmp.write_text(text)
    os.replace(tmp, path)


def part_path(path: Path) -> Path:
    """A temp name beside `path` for a large file written then `os.replace`d into place; the
    process id keeps concurrent writers apart."""
    return path.with_name(f"{path.stem}.{os.getpid()}.part{path.suffix}")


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
