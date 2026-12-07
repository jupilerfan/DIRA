# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from dataclasses import dataclass, field

REFERENCE = dict(
    seed=1, labelers=12, iters=3, model="claude-sonnet-5.5", effort="medium", job_timeout_s=90.0
)


@dataclass(frozen=True)
class Case:
    name: str
    pipeline: str
    source: str
    stack: str
    box: tuple[float, float, float, float]
    classes: tuple[str, ...]
    colors: tuple[str, ...]
    codes: dict[int, int]
    unit_m: float
    description: str
    brief: str
    true_color: tuple[str, ...] = ()
    dequantize: bool = False
    other: int | None = None
    skip: tuple[int, ...] = (0,)
    floors: dict[str, float] = field(default_factory=dict)


CHESAPEAKE = Case(
    name="chesapeake",
    pipeline="examples/pipelines/geotiff.py",
    source="naip_baltimore",
    stack="stack/naip.tif",
    box=(369642.0, 4353844.0, 371642.0, 4355844.0),
    classes=("water", "tree canopy", "low vegetation", "barren", "impervious"),
    colors=("#00c5ff", "#267300", "#a3ff72", "#ffaa00", "#9c9c9c"),
    codes={1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
    unit_m=14.0,
    floors={"labeling": 0.60, "map_f1": 0.25},
    description=(
        "1 m NAIP aerial photo, 2013 to 2014, in the Chesapeake Bay watershed; red, green, blue "
        "and near-infrared bands."
    ),
    brief="""# Classes

- water: open water, rivers, ponds, wetlands with standing water.
- tree canopy: trees and shrubs, including canopy over roads and roofs.
- low vegetation: grass, lawns, crops, pasture, bare-looking fields with a green cover.
- barren: bare soil, sand, beaches, quarries, construction sites without pavement.
- impervious: roofs, roads, parking lots, driveways and other paved or built surfaces.
""",
)

CDL = Case(
    name="cdl",
    pipeline="examples/pipelines/sentinel2.py",
    source="s2_iowa",
    stack="stack/s2.tif",
    box=(147595.0, 2054675.0, 152595.0, 2059675.0),
    classes=("corn", "soybean", "other"),
    colors=("#ffd300", "#267000", "#bfbfbf"),
    codes={1: 0, 5: 1},
    unit_m=10.0,
    description=(
        "Sentinel-2 biweekly composites, March to October 2025, central Iowa, 10 m, "
        "reflectance 0 to 1."
    ),
    brief="""# Classes

- corn: corn fields of the 2025 season. Green-up comes later than winter crops and the canopy
  closes in early July; it stays green into September.
- soybean: soybean fields of the 2025 season. Green-up comes a few weeks after corn, and the
  canopy turns yellow and senesces in September.
- other: everything else: grass, pasture, hay, forest, water, roads and buildings.
""",
    true_color=("b04", "b03", "b02"),
    dequantize=True,
    other=2,
    floors={"labeling": 0.25, "map_f1": 0.45},
    skip=(0, 26, 225, 226, 228, *range(230, 242), 254),
)

CASES = {c.name: c for c in (CHESAPEAKE, CDL)}
