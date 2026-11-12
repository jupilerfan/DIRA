# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The judge as a sampler: every `every` iterations it shows a VLM `views` random views of the
region, imagery beside the map, and asks which regions to label next and what to look for there.
Its answers become region picks with hints."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from dira import Sampler, quadtree, read, render, spatial
from dira.samplers import Pick, SampleContext

MAP_PX = 128  # map panel cells a side, painted from the mapped pixels inside the view
SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "hint": {"type": "string"}},
                "required": ["path", "hint"],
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
        if p is None or ctx.predicted_probs is None:  # nothing to review without a map
            return []
        if self.every < 1 or (p.iteration + 1) % self.every:
            return []
        paths = self.paths(ctx)
        if not paths:
            return []
        sheet = self.sheet(p, paths)
        web = "web" in ctx.capabilities
        answer = ctx.ask(self.prompt(p.pipeline, paths, web), SCHEMA, image=sheet) or {}
        out = []
        for task in answer.get("tasks") or []:
            hint = " ".join(str(task.get("hint", "")).split())
            path = str(task.get("path") or "").strip()
            try:
                quadtree.parse(path)
            except ValueError:  # the VLM's path: fall back to a view it saw
                path = paths[len(out) % len(paths)]
            if hint:
                out.append(Pick(view_path=path, hint=hint))
        return out[:n]

    def paths(self, ctx: SampleContext) -> list[str]:
        """Views at distinct zooms, from zoom 2 to the leaf, each around a random mapped place."""
        ds = ctx.dataset
        depth = quadtree.depth(ds, ctx.unit_m)
        zooms = list(range(min(2, depth), depth + 1)) or [depth]
        if ctx.places is None or not len(ctx.places):
            return []
        out = []
        for z in np.resize(ctx.rng.permutation(zooms), self.views):
            lon, lat = ctx.places[int(ctx.rng.integers(len(ctx.places)))]
            out.append(quadtree.path_at(ds, lon, lat, int(z)))
        return out

    def sheet(self, run, paths: list[str]):
        """One image of the views, each the imagery on the left and the map on the right."""
        pipeline, ds = run.pipeline, run.pipeline.dataset
        m = run.current_map()
        fx, fy = quadtree.fracs(ds, m.places[:, 0], m.places[:, 1])
        pal = render.palette(pipeline.classes, pipeline.colors)
        panels = []
        for i, path in enumerate(paths):
            lon, lat, width_m = spatial.square_of(ds, path)
            time_indices = [read.clearest_time_index(ds, (lon, lat), width_m)]
            left = spatial.view_image(pipeline, path, time_indices, read.default_exprs(ds), None)
            across = width_m / abs(float(m.layout.transform.a))  # map pixels across the view
            cls = map_panel(path, fx, fy, m.map_class, across)
            right = Image.fromarray(render.colorize(cls, pal)).resize(left.size, Image.NEAREST)
            title = f'view {i + 1} · path "{path}"'
            pair = (np.asarray(left), np.asarray(right))
            panels.append(render.panel(*pair, pipeline.classes, pal, title=title))
        w, h = max(x.width for x in panels), max(x.height for x in panels)
        cols = math.ceil(math.sqrt(len(panels)))
        out = Image.new("RGB", (cols * w, math.ceil(len(panels) / cols) * h), (255, 255, 255))
        for i, x in enumerate(panels):
            out.paste(x, ((i % cols) * w, (i // cols) * h))
        path = run.it_dir() / "judge_views.png"
        out.save(path)
        return path

    def prompt(self, pipeline, paths: list[str], web: bool = False) -> str:
        quoted = ", ".join(f'"{q}"' for q in paths)
        return (
            f"You review a land-cover map of {pipeline.name}. Classes: "
            f"{', '.join(pipeline.classes)}.\n\n"
            f"Attached is one image of {len(paths)} views of the region, each named by its "
            f"quadtree path (quadrant digits from the whole region: {quadtree.QUADRANTS}). "
            f"The views: {quoted}. Each shows the imagery on the left and the map on the "
            "right.\n\n"
            "Name up to three places where new labels would fix the map most: in `path`, a "
            "view's path or a quadrant of it; in `hint`, the class to find and what it looks "
            "like there. Labelers read each hint, search that region and label one place."
            + (
                "\n\nYou may search the web for context, such as the region's crop calendar or "
                "what each class looks like there."
                if web
                else ""
            )
        )


def map_panel(
    path: str, fx: np.ndarray, fy: np.ndarray, map_class: np.ndarray, across: float
) -> np.ndarray:
    """(n, n) class codes of the view at `path`, painted from the mapped pixels at fractions
    `fx`, `fy` of the region; -1 where nothing is mapped. `n` is at most MAP_PX and never more
    than the `across` map pixels the view spans, so every cell holds a pixel's centre."""
    n = int(min(MAP_PX, max(1, round(across))))
    x0, y0, x1, y1 = quadtree.box(path)
    inside = quadtree.in_view(path, fx, fy)
    cols = ((fx[inside] - x0) / (x1 - x0) * n).astype(int).clip(0, n - 1)
    rows = ((fy[inside] - y0) / (y1 - y0) * n).astype(int).clip(0, n - 1)
    out = np.full((n, n), -1, dtype=int)
    out[rows, cols] = map_class[inside]
    return out
