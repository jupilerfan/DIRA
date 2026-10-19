# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Views of the region and the tools that need imagery, the map or the features.

`Explorer` is one job's spatial context. Its `view` renders any quadtree view of any dataset
(imagery only, the job's site marked) for a job holding a task; `read` serves it as its `path`
mode, and the latest view is where the job stands. Its `locate` turns a spot of the latest view
(the task's own view before any), as `x` and `y` percent, into an explore task's location;
`claim_task` calls it. Its `review_mistake` tool records the verdict on a
`review` task: `defend` keeps the label and moves the job to the fill sampler's next unlabeled
site, `correct` leaves the job's answer to replace the label. The geometry is in
`dira.quadtree`, the store and the `read_memory`, `claim_task` and `write_memory` tools in
`dira.memory`.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from dira import chips, read, render
from dira.core import Pipeline, read_json
from dira.dataset import IO_LOCK, Dataset
from dira.memory import REVIEW_DECISIONS, Memory, Record, path_of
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

TOOLS = ("review_mistake",)
SEARCH_VIEWS = 12
GRID = (255, 230, 0)  # quadrant lines and digits; never confused with the red unit mark
MARK = (255, 0, 0)


# the cache serves every job's tool threads of the in-process unit server at once
_LABELS: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_CACHE_LOCK = threading.Lock()


def label_arrays(project) -> tuple[np.ndarray, np.ndarray]:
    """(units, class codes) of every label not dropped, abstentions included as -1. Read with
    pyarrow (pandas never loads in a unit server) and cached by the file's mtime."""
    path = project.root / "labels.parquet"
    if not path.exists():
        return np.array([], dtype=int), np.array([], dtype=int)
    key = (str(path), path.stat().st_mtime_ns)
    with _CACHE_LOCK:
        if key not in _LABELS:
            import pyarrow.parquet as pq

            t = pq.read_table(path, columns=["unit", "label", "dropped"])
            keep = ~t["dropped"].to_numpy(zero_copy_only=False).astype(bool)
            units = t["unit"].to_numpy().astype(int)[keep]
            labels = t["label"].to_numpy().astype(int)[keep]
            _LABELS.clear()
            _LABELS[key] = (units, labels)
        return _LABELS[key]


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
    map_class: np.ndarray | None,
    mark: int | None,
    title: str = "",
    data: Dataset | None = None,
) -> PILImage.Image:
    """The view at `path` of `data` (the pipeline's imagery by default) on the imagery's grid,
    `mark` outlined; with `map_class` (the judge's panels) the map of the view beside it."""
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
    left = chips.sheet_image(tiles, OUT_PX)
    if map_class is None:
        return left
    pal = render.palette(pipeline.classes, pipeline.colors)
    cls = np.asarray(map_class[unit_grid(ds, path)]).astype(int)
    right = PILImage.fromarray(render.colorize(cls, pal))
    right = right.resize((OUT_PX, OUT_PX), PILImage.Resampling.NEAREST)
    draw_grid(right, ub)
    if right.size != left.size:  # multi-step imagery sheets are wider; keep the map square
        canvas = PILImage.new("RGB", left.size, (255, 255, 255))
        canvas.paste(right, (0, 0))
        right = canvas
    return render.panel(np.asarray(left), np.asarray(right), pipeline.classes, pal, title=title)


class Explorer:
    """One job's spatial context: the region views a labeler reads through `read(path=...)`, the
    latest of them the place it stands, the pin (`claim_task` with `x` and `y`) that turns a spot
    of that view into an explore task's location, and the `review_mistake` tool. No view shows
    the map; the map read once (train runs after the iteration) feeds the pin's task line."""

    def __init__(self, project: Project, pipeline: Pipeline, mem: Memory, job: str):
        self.project, self.pipeline, self.mem, self.job = project, pipeline, mem, job
        self.ds = pipeline.dataset
        self.n = depth(int(self.ds.side))
        self.path: str | None = None  # the latest view read; None before the first
        self.views = 0

    def doc(self, *, zoom: bool = True, bands: bool = True, timeseries: bool = True) -> str:
        """What `read` says about its `path` mode; the flags are the run's `[ablation]`
        switches, so the text names only the options the tool still has."""
        ds = self.ds
        side = int(ds.side)
        km = side * ds.unit_m / 1000
        leaf_m = side * ds.unit_m / 2**self.n
        opts = (["bands", "expression"] if bands else []) + (
            ["period"] if ds.times and timeseries else []
        )
        if len(opts) > 1:
            apply = f"{', '.join(opts[:-1])} and {opts[-1]} apply; "
        elif opts:
            apply = f"{opts[0]} applies; "
        else:
            apply = ""
        ignored = "buffer" if zoom else "image"
        notes = ", and the notes filed at this path or above" if self.mem.notes_on else ""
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
            f"about {leaf_m:.0f} m wide. Your task's view is the path `claim_task` gives: drop "
            "digits to zoom out, add one to zoom in. A path alone moves you to that view and "
            f"shows it, of `dataset` if given, your site outlined in red; {apply}{ignored} is "
            "ignored. With x and y, percent from the left and top of that view, the path names a "
            f"spot instead, read like lon and lat. {wide}At most {SEARCH_VIEWS} views per job. "
            "The caption gives the zoom, the width in metres, the labels already inside the view "
            f"by class{notes}.",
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
            raise ToolError("claim a task first with `claim_task`; its reply gives your view")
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
        img = view_image(self.pipeline, q, rows, exprs, None, mark, data=data)
        self.path, self.views = join(q), self.views + 1
        fx0, fy0, fx1, fy1 = box(q)
        width = (fx1 - fx0) * int(ds.side) * ds.unit_m
        how = read.how(data, exprs, stretch=False)
        units, codes = label_arrays(self.project)
        inside = np.isin(units, grid.ravel())
        held = Counter(self.pipeline.classes[c] for c in codes[inside] if c >= 0)
        have = ", ".join(f"{k} {v}" for k, v in held.most_common())
        kinds = ("note", "judge") if self.mem.notes_on else ("judge",)
        above = [x for x in self.mem.at(q, st) if x.kind in kinds]
        notes = [x for x in above if len(parse(x.path)) <= len(q)]
        imaged = "" if ds.valid is None else f", {imaged_share(ds, q):.0%} imaged"
        site = "your site outlined in red" if mark is not None else "your site is not in it"
        what = "" if data is ds else f"{data.name}, "
        cap = (
            f'zoom {len(q)} of {self.n}, path "{join(q) or "whole"}", {what}{width:g} m across, '
            f"{how}{imaged}; {site}; labels inside this view: {have or 'none'}; {len(notes)} notes "
            f"at this path or above. Quadrants: {QUADRANTS}. `read` with this path and x and y "
            "reads a spot of it."
        )
        return [cap, Image(data=chips.png(img), format="png")]

    def lonlat(self, path, x, y) -> tuple[float, float]:
        """The WGS84 point `x`, `y` percent into the view at `path`, which must be a valid one."""
        return lonlat_at(self.ds, path_of(path, self.n), x, y)

    def locate(self, rec: Record, x: float | None, y: float | None) -> Record:
        """Pin the held explore task `rec` at `x`, `y` percent of the latest view (the task's own
        view before any was read); the located record, `read` still to be bound by the caller."""
        ds = self.ds
        if rec.kind != "explore":
            raise ToolError(
                f"{rec.id} is a {rec.kind} task at unit {rec.unit}; x and y pin an explore task"
            )
        if rec.unit is not None:
            raise ToolError(f"{rec.id} already sits at unit {rec.unit}; label it with `read`")
        if x is None or y is None or not (0 <= x <= 100 and 0 <= y <= 100):
            raise ToolError("give both x and y as percentages 0..100 of the latest view")
        path = self.path if self.path is not None else rec.path
        if not path and ds.tiled:
            raise ToolError("read a view first (`read` with your task's path), then pin in it")
        unit = unit_at(ds, path_of(path or "", self.n), x, y)
        labeled, _ = label_arrays(self.project)
        if (labeled == unit).any():
            raise ToolError(f"unit {unit} at that spot is labeled; pick another spot")
        if ds.valid is not None and not ds.valid[unit]:
            raise ToolError(f"unit {unit} has no imagery (black); pick another spot")
        if str(ds.tile_of([unit])[0]) in self.project.holdout:
            raise ToolError(f"unit {unit} is in a tile held out for evaluation; pick another spot")
        meta = self.pipeline.site(unit) | {"found_by": self.job, "x": x, "y": y}
        return self.mem.locate(rec.id, self.job, unit, path_of_unit(ds, unit, self.n), meta)

    # ---- tools
    def tools(self, bind: Callable[[int], None]) -> dict[str, Callable]:
        return {"review_mistake": self._review_mistake(bind)}

    def _review_mistake(self, bind: Callable[[int], None]) -> Callable:
        project, pipeline, mem, job, ds, n = (
            self.project,
            self.pipeline,
            self.mem,
            self.job,
            self.ds,
            self.n,
        )

        def review_mistake(decision: str, reason: str) -> str:
            """Your verdict on the review task you hold, with the `reason`. `correct`: the label
            is wrong; answer with the right class for this location, which replaces it.
            `defend`: the label is right, or you cannot tell; it stays, and the reply gives a new
            unlabeled location, which your answer labels from the imagery."""
            rec = mem.held(job)
            if rec is None or rec.kind != "review":
                raise ToolError("claim a review task first; review_mistake is for its holder")
            if decision not in REVIEW_DECISIONS:
                raise ToolError("decision must be correct or defend")
            refill = None
            if decision == "defend":
                ranked = self.spare()
                sep = float(project.k.get("min_sep_m", 0.0))
                xy = pipeline.unit_xy if sep > 0 else None

                def refill(st):
                    taken = set(mem.by_unit(st))
                    live = sorted(mem.live_units(st))
                    for u in (int(u) for u in ranked if int(u) not in taken):
                        if (
                            xy is not None
                            and live
                            and (np.hypot(*(xy[live] - xy[u]).T) < sep).any()
                        ):
                            continue
                        site = pipeline.site(u)  # no map class: the labeler reads the imagery
                        return "label", u, path_of_unit(ds, u, n), site
                    return None

            rec, new = mem.review(rec.id, job, decision, reason, refill)
            if decision == "correct":
                return (
                    f"{rec.id}: to correct. Your location is still unit {rec.unit}: answer with "
                    "the right class; it replaces the label. An unknown answer keeps the label."
                )
            if new is None or new.unit is None:
                return (
                    f"{rec.id}: defended; the label stays and no new location is free. Answer "
                    f"with the class you defend for unit {rec.unit}."
                )
            bind(new.unit)
            return (
                f"{rec.id}: defended; the label stays.\n{mem.render(new)}\nYour location is now "
                f"unit {new.unit}, a new unlabeled location: `read` it at the lon and lat above "
                "and label it from the imagery."
            )

        return review_mistake

    def spare(self) -> list[int]:
        """The units the sample step ranked past the batch with the pipeline's last sampler
        (`dira.sample.spare`): where a job that defends a mistake labels instead."""
        nx = read_json(self.project.it_dir(self.project.iteration - 1) / "next.json", {})
        return [int(u) for u in (nx.get("spare") or {}).get("units", [])]
