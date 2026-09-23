# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""An iteration's outputs under dira/out/<name>/: map.tif (class code with the palette as a
colormap, confidence in percent), labels.geojson (every label as a WGS84 point), report.md and
diagnostics.html (the shared memory on a map, every agent's session, and the latency profile)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp

from dira import diagnostics, render
from dira.core import part_path, read_json
from dira.project import Project
from dira.stop import history

NODATA = 255
FILES = {
    "map": "map.tif",
    "labels": "labels.geojson",
    "report": "report.md",
    "html": "diagnostics.html",
}
CV_NOTE = (
    "CV F1 is cross-validation on the agent's own labels (cell-grouped folds), not accuracy "
    "against ground truth."
)


def class_band(dst, band: int, classes: list[str], colors: list[str] | None) -> None:
    dst.set_band_description(
        band, "class code: " + ", ".join(f"{i} {n}" for i, n in enumerate(classes))
    )
    pal = render.palette(classes, colors)
    dst.write_colormap(
        band, {i: tuple(int(v) for v in pal[i]) + (255,) for i in range(len(classes))}
    )


def _grid(project: Project, arr: np.ndarray) -> np.ndarray:
    ds = project.pipeline.dataset
    h, w = ds.grid_shape()
    return arr.reshape(int(ds.side), int(ds.side))[:h, :w]


def write_map(project: Project, t: int, out: Path) -> Path:
    pipeline, it = project.pipeline, project.it_dir(t)
    ds = pipeline.dataset
    transform = ds.unit_transform
    if ds.crs is None or transform is None:
        raise ValueError(f"{type(ds).__name__} is not georeferenced: no crs or unit_transform")
    mc = _grid(project, np.load(it / "map_class.npy"))
    unc = _grid(project, np.load(it / "uncertainty.npy"))
    code = np.where(mc >= 0, mc, NODATA).astype(np.uint8)
    conf = np.where(np.isfinite(unc), np.round((1.0 - unc) * 100), NODATA).astype(np.uint8)
    conf[code == NODATA] = NODATA
    tmp = part_path(out)
    profile = dict(
        driver="GTiff",
        width=code.shape[1],
        height=code.shape[0],
        count=2,
        dtype="uint8",
        nodata=NODATA,
        crs=ds.crs,
        transform=transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    )
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(code, 1)
        dst.write(conf, 2)
        class_band(dst, 1, pipeline.classes, pipeline.colors)
        dst.set_band_description(2, "confidence of the mapped class, percent")
        dst.update_tags(
            classes=json.dumps(pipeline.classes), iteration=str(t), dira=project.meta["name"]
        )
    os.replace(tmp, out)
    return out


def write_labels(project: Project, out: Path) -> Path:
    pipeline = project.pipeline
    df = project.labels()
    xy = pipeline.xy()
    feats = []
    if len(df) and pipeline.dataset.crs is not None:
        units = df["unit"].to_numpy(int)
        crs = pipeline.dataset.crs
        lon, lat = warp(crs, "EPSG:4326", xy[units, 0].tolist(), xy[units, 1].tolist())
        for (i, r), x, y in zip(df.iterrows(), lon, lat):
            code = int(r["label"])
            answer = r.get("answer")
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(x, 6), round(y, 6)]},
                    "properties": {
                        "unit": int(r["unit"]),
                        "class": pipeline.classes[code] if code >= 0 else "unknown",
                        "code": code,
                        "answer": answer if isinstance(answer, str) else None,
                        "confidence": r.get("confidence"),
                        "reason": r.get("reason"),
                        "iteration": int(r["iteration"]),
                        "job": r.get("job"),
                        "dropped": bool(r["dropped"]),
                    },
                }
            )
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return out


def _table(rows: list[dict]) -> str:
    head = "| iteration | labels | jobs | labeled | abstained | dropped | CV F1 | judge | USD |"
    lines = [head, "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f1 = "-" if r.get("cv_f1") is None else f"{r['cv_f1']:.3f}"
        usd = "-" if r.get("usd") is None else f"{r['usd']:.2f}"
        score = "-" if r.get("score") is None else r["score"]
        lines.append(
            f"| {r['iteration']} | {r['n_labels']} | {r.get('n', '-')} | {r.get('labeled', '-')} "
            f"| {r.get('abstained', '-')} | {r.get('dropped', '-')} | {f1} "
            f"| {score} | {usd} |"
        )
    return "\n".join(lines)


def write_report(project: Project, t: int, out: Path) -> Path:
    pipeline, k = project.pipeline, project.k
    rows = []
    for r in history(project):
        d = project.it_dir(r["iteration"])
        s = read_json(d / "label_summary.json", {})
        r |= {x: s.get(x) for x in ("n", "labeled", "abstained", "dropped", "usd")}
        rows.append(r)
    it = project.it_dir(t)
    cv = read_json(it / "cv.json", {})
    verdicts = (r["iteration"] for r in reversed(rows) if r["score"] is not None)
    last = next((i for i in verdicts if i <= t), None)  # the epoch's verdict, carried forward
    judge = read_json(project.it_dir(last) / "judge.json", {}) if last is not None else {}
    spent = project.spent_usd()
    epoch = int(k["iters_per_epoch"])
    cadence = {0: "no judge", 1: "judge every iteration"}.get(
        epoch, f"judge every {epoch} iterations"
    )
    ds = pipeline.dataset
    lines = [
        f"# {project.meta['name']}",
        "",
        f"- Image: `{project.meta['image']}`",
        f"- Classes: {', '.join(pipeline.classes)}",
        f"- Unit: {ds.unit_m:g} m; grid {ds.side} x {ds.side} units, {ds.n_cells} cells",
        f"- Encoder: {type(pipeline.encoder).__name__}; trainer: {type(pipeline.trainer).__name__}",
        f"- Runner: {k.get('runner')} (labelers {k.get('model')}, judge {k.get('judge_model')})",
        f"- Iterations done: {len(rows)}; labels: {int(len(project.active_labels()))}; "
        f"spend: {'n/a' if spent == 0 else f'${spent:.2f}'}; {cadence}",
        "",
        "## Iterations",
        "",
        _table(rows),
        "",
        CV_NOTE,
        "",
    ]
    shares = cv.get("class_shares") or {}
    if shares:
        lines += ["## Map class shares", ""]
        lines += [
            f"- {c}: {v:.1%}" if isinstance(v, float) else f"- {c}: {v}" for c, v in shares.items()
        ]
        lines.append("")
    if judge:
        lines += [
            f"## Judge, iteration {last}: {judge.get('score')}/10",
            "",
            str(judge.get("improve", "")),
            "",
        ]
        for v in judge.get("views") or []:
            lines.append(f'- view "{v.get("path")}": {v.get("note")}')
        lines.append("")
    lines += [
        "## Outputs",
        "",
        f"- `{out.parent / 'map.tif'}`: band 1 class code (colormap), band 2 confidence in "
        "percent, nodata 255",
        f"- `{out.parent / 'labels.geojson'}`: every label as a WGS84 point with class, "
        "confidence, reason, iteration, job, dropped",
        f"- `{out.parent / 'diagnostics.html'}`: the agents' shared memory replayed by "
        "iteration on a satellite map, and where the run's wall clock went",
        f"- run state: `{project.root}` (resume with `run`, halt with `stop`)",
        "",
    ]
    out.write_text("\n".join(lines))
    return out


def export(project: Project, t: int | None = None, out: Path | None = None) -> dict:
    t = project.iteration if t is None else int(t)
    if not (project.it_dir(t) / "map_class.npy").exists():
        done = [i for i, d in project.iterations() if (d / "map_class.npy").exists()]
        if not done:
            raise FileNotFoundError(f"no map yet under {project.root}")
        t = done[-1]
    out = Path(out) if out is not None else Path(project.meta["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    f = {k: out / v for k, v in FILES.items()}
    paths = {
        "map": str(write_map(project, t, f["map"])),
        "labels": str(write_labels(project, f["labels"])),
        "report": str(write_report(project, t, f["report"])),
        "html": str(diagnostics.write(project, t, f["html"])),
    }
    return {"iteration": t, "out_dir": str(out)} | paths
