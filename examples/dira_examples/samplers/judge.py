# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The judge as a sampler: every `every` iterations it shows a VLM `views` random views of the
region, imagery beside the map, and asks which regions to label next and what to look for there.
Its answers become region picks with hints."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from dira import Sampler, domain, quadtree, read, render, spatial
from dira.samplers import Pick, SampleContext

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
        p = ctx.project
        if p is None or self.every < 1 or (p.iteration + 1) % self.every:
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
                out.append(Pick(path=path, hint=hint))
        return out[:n]

    def paths(self, ctx: SampleContext) -> list[str]:
        """Random views at distinct zooms, from zoom 2 to the leaf, each at least half imaged."""
        ds = ctx.project.pipeline.dataset
        depth = quadtree.depth(int(ds.side))
        zooms = [z for z in range(min(2, depth), depth + 1) if z >= ds.min_zoom] or [depth]
        out = []
        for z in np.resize(ctx.rng.permutation(zooms), self.views):
            paths = [quadtree.join(q) for q in ctx.rng.integers(1, 5, (50, int(z)))]
            share = [quadtree.imaged_share(ds, q) for q in paths]
            ok = [q for q, s in zip(paths, share) if s >= 0.5]
            out.append(ok[0] if ok else paths[int(np.argmax(share))])
        return out

    def sheet(self, project, paths: list[str]):
        """One image of the views, each the imagery on the left and the map on the right."""
        pipeline, ds = project.pipeline, project.pipeline.dataset
        map_class = domain.load_map(project.it_dir())
        pal = render.palette(pipeline.classes, pipeline.colors)
        panels = []
        for i, path in enumerate(paths):
            lon, lat, width_m = spatial.square_of(ds, path)
            rows = [read.clearest_row(ds, (lon, lat), width_m)]
            left = spatial.view_image(pipeline, path, rows, read.default_exprs(ds), None)
            cls = np.asarray(map_class[quadtree.unit_grid(ds, path)]).astype(int)
            right = Image.fromarray(render.colorize(cls, pal)).resize(left.size, Image.NEAREST)
            title = f'view {i + 1} · path "{path}"'
            pair = (np.asarray(left), np.asarray(right))
            panels.append(render.panel(*pair, pipeline.classes, pal, title=title))
        w, h = max(x.width for x in panels), max(x.height for x in panels)
        cols = math.ceil(math.sqrt(len(panels)))
        out = Image.new("RGB", (cols * w, math.ceil(len(panels) / cols) * h), (255, 255, 255))
        for i, x in enumerate(panels):
            out.paste(x, ((i % cols) * w, (i // cols) * h))
        path = project.it_dir() / "judge_views.png"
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
            "like there. Labelers read each hint, search that region and label one unit."
            + (
                "\n\nYou may search the web for context, such as the region's crop calendar or "
                "what each class looks like there."
                if web
                else ""
            )
        )
