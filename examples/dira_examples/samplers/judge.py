# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dira import IO_LOCK, Box, Dataset, Sampler, read, render
from dira.core import palette
from dira.dataset import box_at
from dira.layout import transformer
from dira.samplers import Pick, SampleContext

MAP_PX = 128
MIN_SIDE = 448
CLEAR_PX = 32
GRID = 3
COLS = "ABC"
LINE = (255, 230, 0)
SMALLEST = 8
SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "view": {"type": "integer"},
                    "cell": {"type": "string"},
                    "hint": {"type": "string"},
                },
                "required": ["view", "cell", "hint"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["tasks"],
    "additionalProperties": False,
}


class JudgeSampler(Sampler):
    def __init__(self, every: int = 3, views: int = 4):
        self.every, self.views = int(every), int(views)

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        p = ctx.run
        if p is None or ctx.predicted_probs is None:
            return []
        if self.every < 1 or (p.iteration + 1) % self.every:
            return []
        boxes = self.boxes(ctx)
        if not boxes:
            return []
        sheet = self.sheet(p, boxes)
        web = "web" in ctx.capabilities
        answer = ctx.ask(self.prompt(p.pipeline, boxes, web), SCHEMA, image=sheet) or {}
        out = []
        for task in answer.get("tasks") or []:
            hint = " ".join(str(task.get("hint", "")).split())
            try:
                v = int(task.get("view"))
            except (TypeError, ValueError):
                v = 0
            if not 1 <= v <= len(boxes):
                v = len(out) % len(boxes) + 1
            if hint:
                out.append(cell_pick(boxes[v - 1], str(task.get("cell") or ""), hint))
        return out[:n]

    def boxes(self, ctx: SampleContext) -> list[Box]:
        if ctx.places is None or not len(ctx.places):
            return []
        out = []
        for w in np.resize(ctx.rng.permutation(widths(ctx.region, ctx.unit_m)), self.views):
            lon, lat = ctx.places[int(ctx.rng.integers(len(ctx.places)))]
            out.append(box_at(ctx.region.crs, float(lon), float(lat), float(w)))
        return out

    def sheet(self, run, boxes: list[Box]):
        from dira.sample import last_map

        pipeline, ds = run.pipeline, run.pipeline.dataset
        m = last_map(run)
        xs, ys = transformer("EPSG:4326", pipeline.region.crs).transform(
            m.places[:, 0], m.places[:, 1]
        )
        xs, ys = np.asarray(xs), np.asarray(ys)
        pal = palette(pipeline.classes, pipeline.colors)
        to = transformer(pipeline.region.crs, "EPSG:4326")
        panels = []
        for i, b in enumerate(boxes):
            west, south, east, north = b.bounds
            width_m = east - west
            ll = to.transform((west + east) / 2, (south + north) / 2)
            date = clearest_date(ds, ll, width_m, pipeline.region.crs)
            left = imagery(ds, b, date)
            draw_grid(left)
            across = width_m / m.layout.pixel_m
            cls = map_panel(b, xs, ys, m.map_class, across)
            title = f"view {i + 1} · {width_m:g} m wide"
            panels.append(panel(np.asarray(left), cls, pipeline.classes, pal, title=title))
        w, h = max(x.width for x in panels), max(x.height for x in panels)
        cols = math.ceil(math.sqrt(len(panels)))
        out = Image.new("RGB", (cols * w, math.ceil(len(panels) / cols) * h), (255, 255, 255))
        for i, x in enumerate(panels):
            out.paste(x, ((i % cols) * w, (i // cols) * h))
        path = run.it_dir() / "judge_views.png"
        out.save(path)
        return path

    def prompt(self, pipeline, boxes: list[Box], web: bool = False) -> str:
        return (
            f"You review a land-cover map of {pipeline.name}. Classes: "
            f"{', '.join(pipeline.classes)}.\n\n"
            f"Attached is one image of {len(boxes)} views of the region, numbered 1 to "
            f"{len(boxes)}. Each shows the imagery on the left and the map on the right. The "
            f"imagery carries a {GRID} by {GRID} grid of cells: columns {', '.join(COLS)} from "
            f"left to right, rows 1 to {GRID} from top to bottom (A1 is the top-left cell).\n\n"
            "Name up to three places where new labels would fix the map most: in `view`, the "
            "view's number; in `cell`, one cell of its grid, or an empty string for the whole "
            "view; in `hint`, the class to find and what it looks like there. A labeler starts "
            "at the center of that area, reads the hint and labels what it finds."
            + (
                "\n\nYou may search the web for context, such as the region's crop calendar or "
                "what each class looks like there."
                if web
                else ""
            )
        )


def widths(region: Box, unit_m: float) -> list[float]:
    west, south, east, north = region.bounds
    w, smallest = max(east - west, north - south) / 4, SMALLEST * float(unit_m)
    out = []
    while w >= smallest:
        out.append(w)
        w /= 2
    return out or [smallest]


def cell_box(view: Box, cell: str) -> Box:
    c = cell.strip().upper()
    if len(c) != 2 or c[0] not in COLS or not c[1].isdigit() or not 1 <= int(c[1]) <= GRID:
        return view
    col, row = COLS.index(c[0]), int(c[1]) - 1
    west, south, east, north = view.bounds
    dx, dy = (east - west) / GRID, (north - south) / GRID
    return Box(
        view.crs,
        (west + col * dx, north - (row + 1) * dy, west + (col + 1) * dx, north - row * dy),
    )


def imagery(ds: Dataset, box: Box, date: str | None) -> Image.Image:
    west, south, east, north = box.bounds
    w, h = render.size_for(east - west, north - south)
    planes, _ = read.planes(ds, box, read.default_exprs(ds), [date] if date else None, w, h)
    return Image.fromarray(render.to_rgb(planes[0]))


def cell_pick(view: Box, cell: str, hint: str) -> Pick:
    west, south, east, north = cell_box(view, cell).bounds
    lon, lat = transformer(view.crs, "EPSG:4326").transform((west + east) / 2, (south + north) / 2)
    return Pick(float(lon), float(lat), max(east - west, north - south) / 2, hint)


def draw_grid(img: Image.Image) -> None:
    d = ImageDraw.Draw(img)
    w, h = img.size
    for k in range(1, GRID):
        d.line([(w * k // GRID, 0), (w * k // GRID, h)], fill=LINE, width=2)
        d.line([(0, h * k // GRID), (w, h * k // GRID)], fill=LINE, width=2)
    font = ImageFont.load_default(size=max(12, min(w, h) // 16))
    for r in range(GRID):
        for c in range(GRID):
            xy = (w * c // GRID + 5, h * r // GRID + 3)
            d.text(
                xy, f"{COLS[c]}{r + 1}", fill=LINE, font=font, stroke_width=2, stroke_fill=(0, 0, 0)
            )


def map_panel(
    box: Box, xs: np.ndarray, ys: np.ndarray, map_class: np.ndarray, across: float
) -> np.ndarray:
    n = int(min(MAP_PX, max(1, round(across))))
    west, south, east, north = box.bounds
    inside = (xs >= west) & (xs < east) & (ys > south) & (ys <= north)
    cols = ((xs[inside] - west) / (east - west) * n).astype(int).clip(0, n - 1)
    rows = ((north - ys[inside]) / (north - south) * n).astype(int).clip(0, n - 1)
    out = np.full((n, n), -1, dtype=int)
    out[rows, cols] = map_class[inside]
    return out


def clearest_date(ds: Dataset, ll: tuple[float, float], width_m: float, crs) -> str | None:
    if not ds.dates():
        return None
    first = [next(iter(ds.bands))]
    with IO_LOCK:
        arr, labels = ds.read(box_at(crs, *ll, width_m), first, width=CLEAR_PX, height=CLEAR_PX)
    n = np.isfinite(np.asarray(arr)).sum(axis=(1, 2, 3))
    return labels[int(np.flatnonzero(n == n.max())[-1])]


def colorize(class_img: np.ndarray, pal: np.ndarray) -> np.ndarray:
    out = np.zeros(class_img.shape + (3,), dtype=np.uint8)
    valid = class_img >= 0
    out[valid] = pal[class_img[valid]]
    return out


def panel(
    rgb: np.ndarray,
    class_img: np.ndarray,
    classes: list[str],
    pal: np.ndarray,
    title: str = "",
    gap: int = 8,
    legend_h: int = 28,
) -> Image.Image:
    left = Image.fromarray(np.ascontiguousarray(rgb))
    if max(left.size) < MIN_SIDE:
        k = MIN_SIDE / max(left.size)
        size = (round(left.width * k), round(left.height * k))
        left = left.resize(size, Image.Resampling.NEAREST)
    right = Image.fromarray(class_img if class_img.ndim == 3 else colorize(class_img, pal))
    if right.size != left.size:
        right = right.resize(left.size, Image.Resampling.NEAREST)
    w, h = left.size
    out = Image.new("RGB", (2 * w + gap, h + legend_h + (18 if title else 0)), (255, 255, 255))
    y0 = 18 if title else 0
    out.paste(left, (0, y0))
    out.paste(right, (w + gap, y0))
    d = ImageDraw.Draw(out)
    if title:
        d.text((4, 2), title, fill=(0, 0, 0))
    x = 4
    for name, col in zip(classes, pal):
        d.rectangle([x, y0 + h + 8, x + 14, y0 + h + 22], fill=tuple(int(v) for v in col))
        d.text((x + 18, y0 + h + 8), name, fill=(0, 0, 0))
        x += 18 + 7 * len(name) + 14
    return out
