# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Views of the region and the tools that need imagery, the map or the features.

`Explorer` is one job's spatial context. Its `view` renders any quadtree view (imagery beside
the current map with the labels inside it) for the holder of an `explore` task; `read` serves it as
its `path` mode. Its `locate` turns a spot in the latest view, as `x` and `y` percent, into that
job's location; `claim_task` calls it. Its `review_mistake` tool records the verdict on a
`mistake` task: `defend` moves the job to the nearest unlabeled lookalike the map gives the
model's class, `drop` leaves the label to the harness. The geometry is in `dira.quadtree`, the
store and the `read_memory`, `claim_task` and `write_memory` tools in `dira.memory`.
"""

from __future__ import annotations

import threading
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from dira import chips, domain, read, render
from dira.core import Pipeline
from dira.dataset import IO_LOCK, Dataset
from dira.memory import Memory, Record, path_of
from dira.quadtree import (
    QUADRANTS,
    box,
    center_unit,
    depth,
    imaged_share,
    join,
    parse,
    path_of_unit,
    unit_box,
    unit_grid,
)
from dira.read import OUT_PX
from dira.samplers import similarity

if TYPE_CHECKING:
    from dira.project import Project

TOOLS = ("review_mistake",)
SEARCH_VIEWS = 12
LOOKALIKES = 64  # candidates ranked per defend; the first free one is taken
LOOKALIKE_POOL = 20_000  # on a tiled grid, the domain units ranked at most
GRID = (255, 230, 0)  # quadrant lines and digits; never confused with the red unit mark
MARK = (255, 0, 0)


# both caches serve every job's tool threads of the in-process unit server at once
_LABELS: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_MAPS: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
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


def latest_map(project) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The most recent iteration's map and uncertainty, cached by the map file's mtime: the map
    is frozen for the whole iteration, so concurrent in-process jobs read it once."""
    for t in range(project.iteration - 1, -1, -1):
        mc = project.it_dir(t) / "map_class.npy"
        if mc.exists():
            key = (str(mc), mc.stat().st_mtime_ns)
            with _CACHE_LOCK:
                if key not in _MAPS:
                    _MAPS.clear()
                    _MAPS[key] = domain.load(mc.parent)
                return _MAPS[key]
    return None, None


def map_window(ds: Dataset, map_class: np.ndarray, unit: int, width_m: float, out_px: int):
    side = int(ds.side)
    row, col = divmod(int(unit), side)
    m_per_px = width_m / out_px
    top = (row + 0.5) * ds.unit_m - width_m / 2
    left = (col + 0.5) * ds.unit_m - width_m / 2
    px = np.arange(out_px) + 0.5
    rows = np.floor((top + px * m_per_px) / ds.unit_m).astype(int)
    cols = np.floor((left + px * m_per_px) / ds.unit_m).astype(int)
    out = np.full((out_px, out_px), -1, dtype=int)
    ok_r, ok_c = (rows >= 0) & (rows < side), (cols >= 0) & (cols < side)
    grid = np.asarray(map_class[rows[ok_r][:, None] * side + cols[ok_c][None, :]])
    out[np.ix_(ok_r, ok_c)] = grid
    return out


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
) -> PILImage.Image:
    ds = pipeline.dataset
    fx0, fy0, fx1, fy1 = box(path)
    with IO_LOCK:
        arr = np.asarray(ds.region(fx0, fy0, fx1, fy1, OUT_PX, list(rows)), dtype=np.float32)
    ub = unit_box(ds, mark, path, OUT_PX) if mark is not None else None
    tiles = []
    for lab, rgb in read.tiles_of(ds, arr, rows, exprs):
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
    """One job's spatial context: the map it works against (read once, since train runs after
    the iteration), the region views an `explore` holder reads through `read(path=...)`, the pin
    (`claim_task` with `x` and `y`) that turns a spot in the latest view into the job's location,
    the map beside an explore holder's `read` images, and the `review_mistake` tool."""

    def __init__(self, project: Project, pipeline: Pipeline, mem: Memory, job: str):
        self.project, self.pipeline, self.mem, self.job = project, pipeline, mem, job
        self.ds = pipeline.dataset
        self.n = depth(int(self.ds.side))
        self.path: str | None = None  # the latest view read; None before the first
        self.views = 0
        self._map: tuple | None = None
        self._is_explore: bool | None = None  # settled by the first bound read: one task per job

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
                "digits; start from your task's path. The map exists only around labels; black "
                "on the map side is ground not mapped yet. "
            )
        lines = [
            f"path: a view of the mapped region ({km:.1f} km across) instead of your location, "
            "for the holder of an explore task: imagery on the left, the current map on the right "
            f"with its legend, both cut into four quadrants, {QUADRANTS}, numbered on the image. "
            f'Quadrant digits from the whole region joined by "/": "" (whole), "2", "2/4/1"; at '
            f"most {self.n} digits, zoom {self.n} is a leaf about {leaf_m:.0f} m wide. {apply}"
            f"{ignored} is ignored. {wide}At most {SEARCH_VIEWS} views per job. The "
            "caption gives the zoom, the width in metres, the labels already inside the view by "
            f"class{notes}. `claim_task` with x and y, percent "
            "from the left and top of the latest view, pins your location there.",
        ]
        if ds.valid is not None:
            lines.append(
                "Black on both panels of a view is ground without imagery: it holds no map and "
                "cannot be pinned; the caption gives the imaged share of the view."
            )
        return "\n".join(lines)

    def current_map(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self._map is None:
            self._map = latest_map(self.project)
        return self._map

    def held(self, st: dict[str, Record] | None = None) -> Record:
        rec = self.mem.held(self.job, st)
        if rec is None or rec.kind != "explore":
            raise ToolError("claim an `explore` task first; views are for its holder")
        return rec

    def beside(self, unit: int, width_m: float):
        """The map window an explore holder's `read` image shows next to the imagery, else None."""
        if self._is_explore is None:
            rec = self.mem.held(self.job)
            if rec is None:
                return None
            self._is_explore = rec.kind == "explore"
        map_class, _ = self.current_map() if self._is_explore else (None, None)
        if map_class is None:
            return None
        cls = map_window(self.ds, map_class, unit, width_m, read.OUT_PX)
        p = self.pipeline
        return cls, p.classes, render.palette(p.classes, p.colors)

    def view(
        self,
        path: str = "",
        bands: list[str] | None = None,
        expression: str | None = None,
        period: list[int] | None = None,
    ) -> list:
        ds = self.ds
        st = self.mem.state()
        self.held(st)
        q = path_of(path, self.n)
        if self.views >= SEARCH_VIEWS:
            raise ToolError(
                f"{SEARCH_VIEWS} views used: pin a spot in your latest view with `claim_task`, "
                "or answer unknown"
            )
        if len(q) < ds.min_zoom:
            raise ToolError(f"views start at zoom {ds.min_zoom}: start from your task's path")
        unit = center_unit(ds, q)
        exprs, rows = read.image_args(ds, ds.center(unit), bands, expression, period)
        map_class, _ = self.current_map()
        img = view_image(self.pipeline, q, rows, exprs, map_class, unit)
        self.path, self.views = join(q), self.views + 1
        fx0, fy0, fx1, fy1 = box(q)
        width = (fx1 - fx0) * int(ds.side) * ds.unit_m
        how = read.how(ds, exprs, stretch=False)
        units, codes = label_arrays(self.project)
        inside = np.isin(units, unit_grid(ds, q).ravel())
        held = Counter(self.pipeline.classes[c] for c in codes[inside] if c >= 0)
        have = ", ".join(f"{k} {v}" for k, v in held.most_common())
        kinds = ("note", "judge") if self.mem.notes_on else ("judge",)
        above = [x for x in self.mem.at(q, st) if x.kind in kinds]
        notes = [x for x in above if len(parse(x.path)) <= len(q)]
        no_map = "" if map_class is not None else ", no map yet"
        imaged = "" if ds.valid is None else f", {imaged_share(ds, q):.0%} imaged"
        cap = (
            f'zoom {len(q)} of {self.n}, path "{join(q) or "whole"}", {width:g} m across, '
            f"{how}{no_map}{imaged}; "
            f"labels inside this view: {have or 'none'}; {len(notes)} notes at this path or above. "
            f"Quadrants: {QUADRANTS}. `claim_task` with x and y percent of this view pins your "
            "location."
        )
        return [cap, Image(data=chips.png(img), format="png")]

    def locate(self, rec: Record, x: float | None, y: float | None) -> Record:
        """Pin the held explore task `rec` at `x`, `y` percent of the latest view (the whole region
        before any view was read); the located record, `read` still to be bound by the caller."""
        ds = self.ds
        if rec.kind != "explore":
            raise ToolError(
                f"{rec.id} is a {rec.kind} task at unit {rec.unit}; x and y pin an explore task"
            )
        if rec.unit is not None:
            raise ToolError(f"{rec.id} already sits at unit {rec.unit}; label it with `read`")
        if x is None or y is None or not (0 <= x <= 100 and 0 <= y <= 100):
            raise ToolError("give both x and y as percentages 0..100 of the latest view")
        if self.path is None and ds.tiled:
            raise ToolError("read a view first (`read` with your task's path), then pin in it")
        units = unit_grid(ds, self.path or "")
        h, w = units.shape
        unit = int(units[min(int(y / 100 * h), h - 1), min(int(x / 100 * w), w - 1)])
        labeled, _ = label_arrays(self.project)
        if (labeled == unit).any():
            raise ToolError(f"unit {unit} at that spot is labeled; pick another spot")
        if ds.valid is not None and not ds.valid[unit]:
            raise ToolError(f"unit {unit} has no imagery (black); pick another spot")
        if int(self.pipeline.unit_cell[unit]) in self.project.holdout:
            raise ToolError(f"unit {unit} is in a cell held out for evaluation; pick another spot")
        map_class, unc = self.current_map()
        meta = self.pipeline.site(unit, map_class, unc) | {"found_by": self.job, "x": x, "y": y}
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
            """Your verdict on the mistake task you hold, with the `reason`. `drop`: the label is
            wrong or you cannot tell; it leaves the training set, and your answer labels the
            location afresh (or unknown). `defend`: the label is right; `read` then moves to a
            new unlabeled location, and your answer labels that one from the imagery."""
            rec = mem.held(job)
            if rec is None or rec.kind != "mistake":
                raise ToolError("claim a mistake task first; review_mistake is for its holder")
            if decision not in ("drop", "defend"):
                raise ToolError("decision must be drop or defend")
            wrong = str(rec.meta.get("model") or "")  # the out-of-fold class the label disputes
            picked: dict = {}
            look = None
            if decision == "defend":
                ranked, _, _ = self.lookalikes(rec, wrong)
                sep = float(project.k.get("min_sep_m", 0.0))
                xy = pipeline.unit_xy if sep > 0 else None

                def look(st):
                    taken = set(mem.by_unit(st))
                    live = sorted(mem.live_units(st))
                    for u in (int(u) for u in ranked if int(u) not in taken):
                        if (
                            xy is not None
                            and live
                            and (np.hypot(*(xy[live] - xy[u]).T) < sep).any()
                        ):
                            continue
                        picked["unit"] = u
                        site = pipeline.site(u)  # no map class: the labeler reads the imagery
                        return u, path_of_unit(ds, u, n), site
                    return None

            rec, sim = mem.review(rec.id, job, decision, reason, look)
            if decision == "drop":
                return (
                    f"{rec.id}: dropped; the label leaves the training set. `read` still serves "
                    f"unit {rec.unit}: answer with your own label for it, or unknown."
                )
            if sim is None:
                return (
                    f"{rec.id}: defended; no unlabeled lookalike is free. Answer with the class "
                    f"you defend for unit {rec.unit}."
                )
            bind(picked["unit"])
            return (
                f"{rec.id}: defended.\n{mem.render(sim)}\n`read` now serves unit "
                f"{picked['unit']}, a new unlabeled location; label it from the imagery."
            )

        return review_mistake

    def lookalikes(
        self, rec, wrong: str
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Unlabeled units the map gives the model's class, outside the label's cell and the
        held-out cells, nearest first in feature space."""
        pipeline, project = self.pipeline, self.project
        map_class, unc = self.current_map()
        if map_class is None or rec.unit is None or wrong not in pipeline.classes:
            return np.array([], dtype=int), map_class, unc
        target = pipeline.classes.index(wrong)
        F = project.features()
        labeled = project.labels()["unit"].to_numpy().astype(int)
        cand = project.candidates()
        cell = pipeline.unit_cell
        keep = (map_class[cand] == target) & (cell[cand] != cell[rec.unit])
        cand = np.setdiff1d(cand[keep], labeled)
        if pipeline.dataset.tiled and len(cand) > LOOKALIKE_POOL:  # bounded feature reads
            rng = np.random.default_rng(zlib.crc32(str(rec.id).encode()))
            cand = np.sort(rng.choice(cand, LOOKALIKE_POOL, replace=False))
        ref = labeled if len(labeled) else np.asarray([int(rec.unit)])
        return similarity.ranked(F, cand, int(rec.unit), ref, k=LOOKALIKES), map_class, unc
