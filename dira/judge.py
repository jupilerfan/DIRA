# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The judge's review, behind `dira.samplers.judge.JudgeSampler`: side-by-side views of imagery and
map, one sub-agent, a 1 to 10 score, and tasks for the labelers.

On the iteration that closes an epoch (`due`) it draws `n_panels` fresh views of the spatial
quadtree (random paths at distinct zooms in distinct blocks, imagery beside map, the quadrant grid
on both) and writes judge.json (what the stop rule reads). Its findings go to the spatial memory:
one `judge` record per view at that view's path and one at the whole region with the score and
what would reach 10. The sampler turns its tasks into `explore` picks: each a sub-region with a
hint, for an explorer to claim. The sheet keeps its native size."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from dira import domain, quadtree, read, spatial
from dira.agents import prompts
from dira.core import read_json
from dira.project import Project

PANEL_COVER = 0.5  # a view needs this share of imaged units to be judged
INSTRUCTIONS = "JUDGE.md"  # beside BRIEF.md: the owner's words to the judge, read at every review
MAX_INSTRUCTIONS = 4000


def instructions(project_dir: Path) -> str:
    path = Path(project_dir) / INSTRUCTIONS
    return path.read_text().strip()[:MAX_INSTRUCTIONS] if path.exists() else ""


def pick_panels(project: Project, t: int) -> list[str]:
    """`n_panels` view paths at distinct zooms (2 to the leaf) in distinct blocks, each imaged at
    least PANEL_COVER and centred outside the held-out blocks when possible; a zoom with nothing
    that fits falls back to its best-covered view."""
    k, pipeline = project.k, project.pipeline
    rng = project.rng(5, t)
    n = int(k["n_panels"])
    ds = pipeline.dataset
    if ds.tiled:
        return tiled_panels(project, rng, n)
    depth = quadtree.depth(int(ds.side))
    zooms = list(range(min(2, depth), depth + 1))
    out: list[str] = []
    blocks: set[int] = set()
    holdout = project.holdout

    def cover(p: str) -> float:
        return quadtree.imaged_share(ds, p)

    def block_of(p: str) -> int:
        return panel_meta(project, p)["block"]

    def fits(p: str) -> bool:
        c = block_of(p)
        return cover(p) >= PANEL_COVER and c not in blocks and c not in holdout

    for z in np.resize(rng.permutation(zooms), n):
        every = ["/".join(q) for q in itertools.product("1234", repeat=int(z))]
        paths = [every[i] for i in rng.permutation(len(every))]
        path = next((p for p in paths if fits(p)), None)
        if path is None:
            path = max(paths, key=cover)
        blocks.add(block_of(path))
        out.append(path)
    return out


def tiled_panels(project: Project, rng: np.random.Generator, n: int) -> list[str]:
    """Views over the iteration's whole map: its tiles in turn, in random order, each view
    centred in a random mapped block of the tile, at zooms around a block's width."""
    from dira.tiles import as_tiled

    ds = as_tiled(project.pipeline.dataset)
    tiles = domain.tiles(project.it_dir()) or project.domain_tiles()
    blocks = ds.random_blocks(n, rng, exclude=project.holdout, tiles=tiles)
    if not blocks:
        return []
    depth = quadtree.depth(int(ds.side))
    z_block = round(math.log2(int(ds.side) / int(ds.block_units)))
    zooms = sorted({min(max(z, ds.min_zoom), depth) for z in (z_block - 1, z_block, z_block + 1)})
    out: list[str] = []
    for i, z in enumerate(np.resize(rng.permutation(zooms), n)):
        u = int(rng.choice(ds.units_in([blocks[i % len(blocks)]])))
        out.append(quadtree.path_of_unit(ds, u, int(z)))
    return out


def panel_meta(project: Project, path: str) -> dict:
    pipeline = project.pipeline
    ds = pipeline.dataset
    unit = quadtree.center_unit(ds, path)
    depth = quadtree.depth(int(ds.side))
    block = int(pipeline.unit_block[unit])
    zoom = len(quadtree.parse(path))
    return {"path": path, "zoom": zoom, "depth": depth, "block": block, "unit": unit}


def render_panels(
    project: Project, panels: list[str], metas: list[dict], out_dir: Path, t: int
) -> list[Path]:
    pipeline = project.pipeline
    ds = pipeline.dataset
    map_class = domain.load_map(project.it_dir(t))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (path, m) in enumerate(zip(panels, metas)):
        title = f'panel {i + 1} · path "{path}" · zoom {m["zoom"]} of {m["depth"]}'
        lon, lat, width_m = spatial.square_of(ds, path)
        rows = [read.clearest_row(ds, (lon, lat), width_m)]
        exprs = read.default_exprs(ds)
        img = spatial.view_image(pipeline, path, rows, exprs, map_class, None, title=title)
        paths.append(out_dir / f"panel_{i + 1}.png")
        img.save(paths[-1])
    return paths


def sheet_panels(paths: list[Path], out: Path, gap: int = 12) -> Path:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    pw, ph = max(i.width for i in imgs), max(i.height for i in imgs)
    cols = math.ceil(math.sqrt(len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    w = cols * pw + (cols - 1) * gap
    sheet = Image.new("RGB", (w, rows * ph + (rows - 1) * gap), (255, 255, 255))
    for i, img in enumerate(imgs):
        sheet.paste(img, ((i % cols) * (pw + gap), (i // cols) * (ph + gap)))
    sheet.save(out)
    return out


def due(project: Project, t: int | None = None) -> bool:
    """Whether iteration `t` (default: current) closes an epoch: the judge runs every
    `iters_per_epoch` iterations (0: never)."""
    m = int(project.k["iters_per_epoch"])
    t = project.iteration if t is None else t
    return m > 0 and (t + 1) % m == 0


def judge(project: Project, t: int | None = None) -> dict:
    """Score iteration `t` (default: current) on fresh views, file the findings in the memory, and
    write judge.json (what the stop rule reads); a judged iteration returns its judge.json."""
    t = project.iteration if t is None else t
    it = project.it_dir(t)
    filed = read_json(it / "judge.json")  # a resumed iteration: its findings are already filed
    if filed is not None:
        return filed
    panels = pick_panels(project, t)
    out_dir = it / "panels"
    metas = [panel_meta(project, p) for p in panels]
    paths = render_panels(project, panels, metas, out_dir, t)
    sheet = sheet_panels(paths, out_dir / "panels.png")
    ds = project.pipeline.dataset
    extra = instructions(project.project_dir)
    units = [quadtree.units_across(ds, p) for p in panels]
    prompt = prompts.judge(project.pipeline, panels, units, extra, web=project.web)
    job = project.unit_job(prompt, it / "runs" / "judge", prompts.JUDGE_SCHEMA, "judge", sheet)
    res = project.run(job, model=project.k.get("judge_model"))
    data = res.data or {}
    usd = None if res.cost_usd is None else round(res.cost_usd, 4)
    project.ledger({"stage": "judge", "iteration": t, "n": 1, "usd": usd})
    tasks = [t for t in (data.get("tasks") or []) if isinstance(t, dict)]
    views = [v for v in (data.get("views") or []) if isinstance(v, dict) and v.get("note")]
    out = {
        "iteration": t,
        "blocks": [m["block"] for m in metas],
        "panels_meta": metas,
        "score": data.get("score"),
        "improve": data.get("improve", res.note),
        "views": views,
        "tasks": tasks,
        "panels": [str(p.relative_to(project.root)) for p in paths],
        "sheet": str(sheet.relative_to(project.root)),
        "instructions": extra,
        "usd": usd,
    }
    mem = project.memory()
    summary = f"score {out['score']}/10. improve: {out['improve']}"
    mem.add("judge", "", "judge", t, summary, meta={"score": out["score"]})
    known = {m["path"] for m in metas}
    for v in views:
        path = str(v.get("path") or "").strip()
        if path in known:
            mem.add("judge", path, "judge", t, " ".join(str(v["note"]).split()))
    (it / "judge.json").write_text(json.dumps(out, indent=1))
    return out
