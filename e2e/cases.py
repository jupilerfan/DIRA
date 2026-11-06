# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The two end-to-end cases: fixed boxes cut from the research project's staged case data."""

from __future__ import annotations

from dataclasses import dataclass, field

SEED = 1  # picks the box and seeds the run: every run maps the same box


@dataclass(frozen=True)
class Case:
    name: str
    pipeline: str  # copied to dira/pipeline.py, relative to the repo root
    sources: tuple[str, ...]  # staged case folders under $DIRA_E2E_BLOB
    stack: str  # the imagery inside each source
    classes: tuple[str, ...]
    colors: tuple[str, ...]
    codes: dict[int, int]  # truth.tif code -> class index
    box_m: float
    unit_m: float
    description: str
    brief: str
    dequantize: bool = False  # uint8 S2 composites -> uint16 DN
    other: int | None = None  # the class of every code not in `codes` or `skip`; None: no data
    skip: tuple[int, ...] = (0,)  # no data, and codes left out of the scores
    # a reference run (SEED and the default settings) fails under these: labeling, map_f1;
    # each is the mean minus 3 standard deviations of the reference runs, rounded down to 0.05
    floors: dict[str, float] = field(default_factory=dict)


CHESAPEAKE = Case(
    name="chesapeake",
    pipeline="examples/pipelines/geotiff.py",
    sources=("naip_easton", "naip_baltimore", "naip_wv_forest", "naip_ny_farm"),
    stack="stack/naip.tif",
    classes=("water", "tree canopy", "low vegetation", "barren", "impervious"),
    colors=("#00c5ff", "#267300", "#a3ff72", "#ffaa00", "#9c9c9c"),
    codes={1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
    box_m=2000.0,
    unit_m=14.0,
    # 6 reference runs, Nov 6, 2026: labeling 0.72-0.83, map F1 0.37-0.54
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
    sources=("s2_iowa",),
    stack="stack/s2.tif",
    classes=("corn", "soybean", "other"),
    colors=("#ffd300", "#267000", "#bfbfbf"),
    codes={1: 0, 5: 1},  # raw CDL 2025 codes, as the research project scores them
    box_m=5000.0,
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
    dequantize=True,
    other=2,
    # 6 reference runs, Nov 6, 2026: labeling 0.44-0.81, map F1 0.51-0.56
    floors={"labeling": 0.25, "map_f1": 0.45},
    # no data, and double crops and other mixes the research project leaves out (its truth_class_map tag)
    skip=(0, 26, 225, 226, 228, *range(230, 242), 254),
)

CASES = {c.name: c for c in (CHESAPEAKE, CDL)}
