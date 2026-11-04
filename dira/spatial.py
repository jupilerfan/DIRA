# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Views of the region for the labelers.

`Explorer` is one job's spatial context. Its `view` renders any quadtree view of any dataset
(imagery only, the job's site marked) for a job holding a task; `read` serves it as its `path`
mode, and the latest view is where the job stands. Its `locate` turns a spot of the latest view
(the task's own view before any), as `x` and `y` percent, into a region task's location;
`pin` calls it. The geometry is in `dira.quadtree`, the store and the `read_memory`, `pin` and
`write_memory` tools in `dira.memory`.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from dira import chips, read
from dira.core import Pipeline
from dira.dataset import IO_LOCK, Dataset
from dira.memory import REASON_CHARS, Memory, Record, path_of
from dira.quadtree import (
    QUADRANTS,
    box,
    depth,
    imaged_share,
    join,
    lonlat_at,
    parse,
    path_of_unit,
    unit_at,
    unit_box,
    unit_grid,
)
from dira.read import OUT_PX

if TYPE_CHECKING:
    from dira.project import Project

SEARCH_VIEWS = 12
GRID = (255, 230, 0)  # quadrant lines and digits; never confused with the red unit mark
MARK = (255, 0, 0)


# the cache serves every job's tool threads of the in-process tool server at once
_LABELS: dict[tuple, dict] = {}
_CACHE_LOCK = threading.Lock()
LABEL_READ = ["unit", "label", "dropped", "confidence", "reason", "iteration"]


def label_table(project) -> dict[str, np.ndarray] | None:
    """labels.parquet's columns as arrays, read once per change of the file (pyarrow: pandas
    never loads in the tool server); None before any label."""
    path = project.root / "labels.parquet"
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime_ns)
    with _CACHE_LOCK:
        if key not in _LABELS:
            import pyarrow.parquet as pq

            t = pq.read_table(path, columns=LABEL_READ)
            _LABELS.clear()
            _LABELS[key] = {c: t[c].to_numpy(zero_copy_only=False) for c in LABEL_READ}
        return _LABELS[key]


def label_arrays(project) -> tuple[np.ndarray, np.ndarray]:
    """(units, class codes) of every label not dropped, abstentions included as -1."""
    t = label_table(project)
    if t is None:
        return np.array([], dtype=int), np.array([], dtype=int)
    keep = ~t["dropped"].astype(bool)
    return t["unit"].astype(int)[keep], t["label"].astype(int)[keep]


def earlier_labels(project, unit: int) -> list[str]:
    """The labels a unit holds and held, oldest first, one line each: what a labeler sees when a
    sampler sends it back to a labeled unit."""
    t = label_table(project)
    if t is None:
        return []
    at = np.flatnonzero(t["unit"].astype(int) == int(unit))
    at = at[np.argsort(t["iteration"][at], kind="stable")]
    classes = project.pipeline.classes
    out = []
    for i in at:
        code = int(t["label"][i])
        name = classes[code] if 0 <= code < len(classes) else "unknown"
        why = " ".join(str(t["reason"][i] or "").split())[:REASON_CHARS]
        conf = t["confidence"][i] or "no confidence"
        out.append(f"iteration {t['iteration'][i]}: {name} ({conf}) {why}".rstrip())
    return out


def square_of(ds: Dataset, path) -> tuple[float, float, float]:
    """(lon, lat, width_m): the quadtree view at `path` as a WGS84 center and a width."""
    fx0, fy0, fx1, fy1 = box(path)
    side = int(ds.side)
    lon, lat = ds.point((fy0 + fy1) / 2 * side, (fx0 + fx1) / 2 * side)
    return lon, lat, (fx1 - fx0) * side * float(ds.unit_m)


# ---- rendering
def draw_grid(img: PILImage.Image, ub: tuple[float, float, float, float] | None) -> None:
    d = ImageDraw.Draw(img)
    n = img.size[0]
    m = n // 2
    d.line([(m, 0), (m, n)], fill=GRID, width=2)
    d.line([(0, m), (n, m)], fill=GRID, width=2)
    font = ImageFont.load_default(size=28)
    for k, (x, y) in enumerate([(6, 2), (m + 6, 2), (6, m + 2), (m + 6, m + 2)], 1):
        d.text((x, y), str(k), fill=GRID, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    if ub is None:
        return
    x0, y0, x1, y1 = ub
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if x1 - x0 >= 6:
        d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=MARK, width=2)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d.line([(cx + 5 * dx, cy + 5 * dy), (cx + 18 * dx, cy + 18 * dy)], fill=MARK, width=2)


def view_image(
    pipeline: Pipeline,
    path,
    rows: Sequence[int],
    exprs: Sequence[str],
    mark: int | None,
    data: Dataset | None = None,
) -> PILImage.Image:
    """The view at `path` of `data` (the pipeline's imagery by default) on the imagery's grid,
    `mark` outlined."""
    ds = pipeline.dataset
    data = ds if data is None else data
    lon, lat, width_m = square_of(ds, path)
    names = read.names_in(data, exprs)
    with IO_LOCK:
        arr = data.read(lon, lat, width_m, list(names), list(rows), OUT_PX)
    arr = np.asarray(arr, dtype=np.float32)
    ub = unit_box(ds, mark, path, OUT_PX) if mark is not None else None
    tiles = []
    for lab, rgb in read.tiles_of(data, arr, rows, exprs, names):
        img = PILImage.fromarray(rgb)
        draw_grid(img, ub)
        tiles.append((lab if len(rows) > 1 else "", np.asarray(img)))
    return chips.sheet_image(tiles, OUT_PX)


class Explorer:
    """One job's spatial context: the region views a labeler reads through `read(path=...)`, the
    latest of them the place it stands, and the pin (`pin` with `x` and `y`) that turns a
    spot of that view into a region task's location. No view shows the map."""

    def __init__(self, project: Project, pipeline: Pipeline, mem: Memory, job: str):
        self.project, self.pipeline, self.mem, self.job = project, pipeline, mem, job
        self.ds = pipeline.dataset
        self.n = depth(int(self.ds.side))
        self.path: str | None = None  # the latest view read; None before the first
        self.views = 0
        self.notes = "memory" in project.capabilities("labeler")  # captions count notes it can read

    def doc(self, series: bool) -> str:
        """What `read` says about its `path` mode; `series` when any dataset has dates."""
        ds = self.ds
        side = int(ds.side)
        km = side * ds.unit_m / 1000
        leaf_m = side * ds.unit_m / 2**self.n
        apply = "bands, expression and period apply" if series else "bands and expression apply"
        wide = ""
        if ds.tiled:
            wide = (
                f"The region is too large to view whole: a path needs at least {ds.min_zoom} "
                "digits. "
            )
        lines = [
            f"path: a view of the region ({km:.1f} km across), cut into four quadrants, "
            f"{QUADRANTS}, numbered on the image. Quadrant digits from the whole region joined "
            f'by "/": "" (whole), "2", "2/4/1"; at most {self.n} digits, zoom {self.n} is a leaf '
            f"about {leaf_m:.0f} m wide. Your task's view is the path your task gives: drop "
            "digits to zoom out, add one to zoom in. A path alone moves you to that view and "
            f"shows it, of `dataset` if given, your site outlined in red; {apply}; buffer is "
            "ignored. With x and y, percent from the left and top of that view, the path names a "
            f"spot instead, read like lon and lat. {wide}At most {SEARCH_VIEWS} views per job. "
            "The caption gives the zoom, the width in metres and the labels already inside the "
            "view by class"
            + (", and how many notes are filed at this path or above." if self.notes else "."),
        ]
        if ds.valid is not None:
            lines.append(
                "Black in a view is ground without imagery: it cannot be labeled; the caption "
                "gives the imaged share of the view."
            )
        return "\n".join(lines)

    def held(self, st: dict[str, Record] | None = None) -> Record:
        rec = self.mem.held(self.job, st)
        if rec is None:
            raise ToolError("you hold no task")
        return rec

    def view(
        self,
        path: str = "",
        data: Dataset | None = None,
        bands: list[str] | None = None,
        expression: str | None = None,
        period: list[str] | None = None,
    ) -> list:
        """Move to the view at `path` and show it: `data` (the imagery by default) over the
        view's square, the job's site outlined when it lies inside."""
        ds = self.ds
        data = ds if data is None else data
        st = self.mem.state()
        rec = self.held(st)
        q = path_of(path, self.n)
        if self.views >= SEARCH_VIEWS:
            raise ToolError(
                f"{SEARCH_VIEWS} views used: read places with lon and lat, or a path with x and y"
            )
        if len(q) < ds.min_zoom:
            raise ToolError(f"views start at zoom {ds.min_zoom}: start from your task's path")
        grid = unit_grid(ds, q)
        mark = rec.unit if rec.unit is not None and np.isin(rec.unit, grid) else None
        exprs, rows = read.image_args(data, bands, expression, period)
        img = view_image(self.pipeline, q, rows, exprs, mark, data=data)
        self.path, self.views = join(q), self.views + 1
        fx0, fy0, fx1, fy1 = box(q)
        width = (fx1 - fx0) * int(ds.side) * ds.unit_m
        how = read.how(data, exprs, stretch=False)
        units, codes = label_arrays(self.project)
        inside = np.isin(units, grid.ravel())
        held = Counter(self.pipeline.classes[c] for c in codes[inside] if c >= 0)
        have = ", ".join(f"{k} {v}" for k, v in held.most_common())
        notes = ""
        if self.notes:
            above = [x for x in self.mem.at(q, st) if x.kind == "note"]
            n = sum(1 for x in above if len(parse(x.path)) <= len(q))
            notes = f"; {n} notes at this path or above"
        imaged = "" if ds.valid is None else f", {imaged_share(ds, q):.0%} imaged"
        site = "your site outlined in red" if mark is not None else "your site is not in it"
        what = "" if data is ds else f"{data.name}, "
        cap = (
            f'zoom {len(q)} of {self.n}, path "{join(q) or "whole"}", {what}{width:g} m across, '
            f"{how}{imaged}; {site}; labels inside this view: {have or 'none'}{notes}. "
            f"Quadrants: {QUADRANTS}. `read` with this path and x and y reads a spot of it."
        )
        return [cap, Image(data=chips.png(img), format="png")]

    def lonlat(self, path, x, y) -> tuple[float, float]:
        """The WGS84 point `x`, `y` percent into the view at `path`, which must be a valid one."""
        return lonlat_at(self.ds, path_of(path, self.n), x, y)

    def locate(self, rec: Record, x: float | None, y: float | None) -> Record:
        """Pin the held region task `rec` at `x`, `y` percent of the latest view (the task's own
        view before any was read); the located record, `read` still to be bound by the caller."""
        ds = self.ds
        if rec.unit is not None:
            raise ToolError(f"{rec.id} already sits at unit {rec.unit}; label it with `read`")
        if x is None or y is None or not (0 <= x <= 100 and 0 <= y <= 100):
            raise ToolError("give both x and y as percentages 0..100 of the latest view")
        path = self.path if self.path is not None else rec.path
        if not path and ds.tiled:
            raise ToolError("read a view first (`read` with your task's path), then pin in it")
        unit = unit_at(ds, path_of(path or "", self.n), x, y)
        region = parse(rec.path)
        if parse(path_of_unit(ds, unit, self.n))[: len(region)] != region:
            raise ToolError(f'that spot is outside your task\'s region "{rec.path}"; pin inside it')
        labeled, _ = label_arrays(self.project)
        if (labeled == unit).any():
            raise ToolError(f"unit {unit} at that spot is labeled; pick another spot")
        if ds.valid is not None and not ds.valid[unit]:
            raise ToolError(f"unit {unit} has no imagery (black); pick another spot")
        meta = self.pipeline.site(unit) | {"found_by": self.job, "x": x, "y": y}
        return self.mem.locate(rec.id, self.job, unit, path_of_unit(ds, unit, self.n), meta)
