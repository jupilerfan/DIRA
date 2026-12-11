# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import os
import pickle  # nosec B403
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from dira import domain
from dira import labels as lab
from dira.core import palette, part_path, read_json
from dira.layout import WINDOW, overlaps
from dira.run import Run
from dira.train import MODEL, SUMMARY

FILES = {"map": "map.tif", "labels": "labels.parquet", "report": "report.md"}
CHANGE_NOTE = (
    "Changed is the share of the pixels mapped in both iterations whose class changed, "
    "what the stop rule reads; it is not accuracy against ground truth."
)


NODATA = 255


def class_band(dst, band: int, classes: list[str], colors: list[str] | None) -> None:
    dst.set_band_description(
        band, "class code: " + ", ".join(f"{i} {n}" for i, n in enumerate(classes))
    )
    pal = palette(classes, colors)
    dst.write_colormap(
        band, {i: tuple(int(v) for v in pal[i]) + (255,) for i in range(len(classes))}
    )


def to_codes(mc: np.ndarray, unc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    code = np.where(mc >= 0, mc, NODATA).astype(np.uint8)
    conf = np.where(np.isfinite(unc), np.round((1.0 - unc) * 100), NODATA).astype(np.uint8)
    conf[code == NODATA] = NODATA
    return code, conf


@contextmanager
def map_file(path: Path, layout, classes: list[str], colors: list[str] | None, tags: dict):
    import rasterio

    tmp = part_path(path)
    profile = dict(
        driver="GTiff",
        width=layout.width,
        height=layout.height,
        count=2,
        dtype="uint8",
        nodata=NODATA,
        crs=layout.crs,
        transform=layout.transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        sparse_ok=True,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(tmp, "w", **profile) as dst:
        yield dst
        class_band(dst, 1, classes, colors)
        dst.set_band_description(2, "confidence of the mapped class, percent")
        dst.update_tags(classes=json.dumps(classes), **{k: str(v) for k, v in tags.items()})
    os.replace(tmp, path)


def write_window(dst, layout, window, pixels: np.ndarray, map_class, unc) -> None:
    from rasterio.windows import Window

    r0, c0, h, w = window
    rows, cols = np.divmod(np.asarray(pixels, dtype=np.int64), layout.width)
    mc = np.full((h, w), -1, dtype=np.int16)
    un = np.full((h, w), np.nan, dtype=np.float32)
    mc[rows - r0, cols - c0] = map_class
    un[rows - r0, cols - c0] = unc
    code, conf = to_codes(mc, un)
    win = Window.from_slices((r0, r0 + h), (c0, c0 + w))
    dst.write(code, 1, window=win)
    dst.write(conf, 2, window=win)


def by_window(layout, pixels: np.ndarray) -> dict[tuple, np.ndarray]:
    rows, cols = np.divmod(np.asarray(pixels, dtype=np.int64), layout.width)
    keys = (rows // WINDOW) * (layout.width // WINDOW + 1) + cols // WINDOW
    out: dict[tuple, np.ndarray] = {}
    order = np.argsort(keys, kind="stable")
    bounds = np.flatnonzero(np.diff(keys[order])) + 1
    for part in np.split(order, bounds) if len(order) else []:
        out[layout.window_of(int(pixels[part[0]]))] = part
    return out


def full_map(run, t: int, out: Path) -> Path:
    pipeline, lay = run.pipeline, run.layout
    path = run.it_dir(t) / MODEL
    if not path.exists():
        raise ValueError(f"iteration {t} has no model: it had no labels to train on")
    model = pickle.loads(path.read_bytes())  # nosec B301
    span = run.span
    windows = [w for w in lay.windows() if overlaps(span, w)]
    tags = {"iteration": t, "dira": run.meta["name"], "full": True}
    with map_file(out, lay, pipeline.classes, pipeline.colors, tags) as dst:
        for i, w in enumerate(windows):
            run.progress(stage="full map", mapped=[i, len(windows)])
            if domain.feature_path(run.root, w).exists():
                pixels, F = domain.window_features(run.root, pipeline.encoder, w)
            else:
                F = np.asarray(pipeline.encoder.encode(*w), dtype=np.float32)
                pixels, F = domain.valid(F, w, lay.width)
            keep = lay.in_region(pipeline.region, pixels)
            pixels, F = pixels[keep], F[keep]
            P = model.predict_proba(F) if len(F) else np.zeros((0, len(pipeline.classes)))
            write_window(dst, lay, w, pixels, P.argmax(1), 1.0 - P.max(1))
    return out


def write_map(run: Run, t: int, out: Path) -> Path:
    pipeline, lay = run.pipeline, run.layout
    m = run.current_map(t)
    tags = {"iteration": t, "dira": run.meta["name"]}
    with map_file(out, lay, pipeline.classes, pipeline.colors, tags) as dst:
        for w, at in by_window(lay, m.pixels).items():
            write_window(dst, lay, w, m.pixels[at], m.map_class[at], m.uncertainty[at])
    return out


def write_labels(run: Run, out: Path) -> Path:
    src = run.root / lab.FILE
    if src.exists():
        shutil.copyfile(src, out)
    else:
        lab.save(out, lab.empty())
    return out


def _table(rows: list[dict]) -> str:
    head = "| iteration | labels | jobs | committed | failed | no pick label | changed | USD |"
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        changed = "-" if r.get("changed") is None else f"{r['changed']:.1%}"
        usd = "-" if not r.get("usd") else f"{r['usd']:.2f}"
        lines.append(
            f"| {r['iteration']} | {r['n_labels']} | {r.get('n', '-')} | {r.get('committed', '-')} "
            f"| {r.get('failed', '-')} | {r.get('no_pick_label', '-')} | {changed} | {usd} |"
        )
    return "\n".join(lines)


def write_report(run: Run, t: int, out: Path) -> Path:
    pipeline, settings = run.pipeline, run.settings
    rows = run.history("n", "committed", "failed", "no_pick_label", "usd")
    it = run.it_dir(t)
    summary = read_json(it / SUMMARY, {})
    has_map = (it / domain.PROBS).exists()
    spent = run.spent_usd()
    tokens = run.tokens()
    used = f"{tokens['input'] + tokens['cache_read']:,} in, {tokens['output']:,} out"
    lines = [
        f"# {run.meta['name']}",
        "",
        f"- Image: `{run.meta['image']}`",
        f"- Classes: {', '.join(pipeline.classes)}",
        f"- Labeled square: {pipeline.unit_m:g} m"
        + (
            f"; map {run.layout.height} x {run.layout.width} pixels, the last iteration "
            f"mapped {summary.get('pixels', 0):,} in {summary.get('windows', 0)} windows"
            if pipeline.makes_map
            else ""
        ),
        f"- Encoder: {type(pipeline.encoder).__name__}; trainer: {type(pipeline.trainer).__name__}"
        if pipeline.makes_map
        else "- No encoder or trainer: the run only labels, it makes no map",
        f"- Runner: {settings.get('runner')} ({settings.get('model')})",
        f"- Iterations done: {len(rows)}; labels: {int(run.labels()['label'].notna().sum())}; "
        f"tokens: {used}; cost the CLI reported: {'n/a' if spent == 0 else f'${spent:.2f}'}",
        "",
        "## Iterations",
        "",
        _table(rows),
        "",
    ]
    if has_map:
        lines += [CHANGE_NOTE, ""]
    shares = summary.get("class_shares") or {}
    if shares:
        lines += ["## Map class shares", ""]
        lines += [
            f"- {c}: {v:.1%}" if isinstance(v, float) else f"- {c}: {v}" for c, v in shares.items()
        ]
        lines.append("")
    lines += ["## Outputs", ""]
    if has_map:
        lines.append(
            f"- `{out.parent / 'map.tif'}`: band 1 class code (colormap), band 2 confidence in "
            "percent, nodata 255"
        )
    lines += [
        f"- `{out.parent / 'labels.parquet'}`: every label and note, GeoParquet in WGS84 with "
        "label, note, attributes, job and iteration",
        f"- run state: `{run.root}` (resume with `run`, halt with `stop`)",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export(run: Run, t: int | None = None, out: Path | None = None, full: bool = False) -> dict:
    t = run.iteration if t is None else int(t)
    done = run.mapped()
    if done and not (run.it_dir(t) / domain.PROBS).exists():
        t = done[-1][0]
    has_map = bool(done)
    out = Path(out) if out is not None else Path(run.meta["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    f = {k: out / v for k, v in FILES.items()}
    paths = {}
    if has_map:
        made = full_map(run, t, f["map"]) if full else write_map(run, t, f["map"])
        paths["map"] = str(made)
    paths |= {
        "labels": str(write_labels(run, f["labels"])),
        "report": str(write_report(run, t, f["report"])),
    }
    return {"iteration": t, "out_dir": str(out)} | paths
