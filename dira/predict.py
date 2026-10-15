# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Large-scale prediction over a tiled grid: a run's fitted model, encoder and datasets saved as
a bundle that any machine loads without the run, and `predict_tiles`, which maps every unit of
whole tiles, strip by strip, into one class and confidence COG per tile on the run's unit grid.
Each dataset reads from the source given to `load_bundle` (`Dataset.attach`)."""

from __future__ import annotations

import json
import os
import pickle  # nosec B403
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dira.core import part_path
from dira.model import Fitted, lone_fix

NODATA = 255
ROWS = 64


@dataclass
class Bundle:
    encoder: Any
    model: Fitted
    meta: dict
    datasets: list  # the pipeline's datasets, the objects the encoder reads


def versions() -> dict:
    import sklearn

    import dira

    return {"dira": dira.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__}


def save_bundle(project, t: int | None = None, out: Path | None = None) -> Path:
    """The run's model of iteration `t` (default: the last trained), its encoder, datasets and
    pipeline.py under `out` (default: the iteration's `bundle/`)."""
    from dira import train

    if t is None:
        done = [i for i, d in project.iterations() if (d / train.MODEL).exists()]
        if not done:
            raise FileNotFoundError(f"no trained model under {project.root}")
        t = done[-1]
    out = Path(out) if out is not None else project.it_dir(t) / "bundle"
    out.mkdir(parents=True, exist_ok=True)
    pipeline = project.pipeline
    model = train.model_for(project, t)
    (out / "model.pkl").write_bytes(pickle.dumps(model))
    # one pickle: the encoder keeps reading the very dataset objects the bundle attaches
    (out / "parts.pkl").write_bytes(pickle.dumps((pipeline.encoder, pipeline.datasets)))
    (out / "pipeline.py").write_bytes((project.root / "pipeline.py").read_bytes())
    ds = pipeline.dataset
    meta = {
        "name": project.meta["name"],
        "iteration": int(t),
        "classes": list(pipeline.classes),
        "colors": list(pipeline.colors),
        "grid": ds.grid_spec(),
        "versions": versions(),
    }
    (out / "bundle.json").write_text(json.dumps(meta, indent=1))
    return out


def load_bundle(path: Path, sources: dict | None = None) -> Bundle:
    """A saved bundle, each of its datasets reading from `sources[name]`. Loading runs the
    bundle's pipeline.py and unpickles its encoder and model: load only bundles you trust."""
    path = Path(path)
    meta = json.loads((path / "bundle.json").read_text())
    have = versions()
    if have["sklearn"] != meta["versions"]["sklearn"]:
        raise RuntimeError(
            f"the model was fitted with scikit-learn {meta['versions']['sklearn']}, this is "
            f"{have['sklearn']}: install the same version"
        )
    if (path / "pipeline.py").exists() and "dira_pipeline" not in sys.modules:
        from dira.pipelinefile import import_module  # the module the encoder was pickled from

        import_module(path / "pipeline.py")
    if not (path / "parts.pkl").exists():
        raise FileNotFoundError(f"{path} is a bundle from before Oct 2026: save it again")
    encoder, datasets = pickle.loads((path / "parts.pkl").read_bytes())  # nosec B301
    model = pickle.loads((path / "model.pkl").read_bytes())  # nosec B301
    b = Bundle(encoder, model, meta, datasets)
    if sources is not None and datasets[0].name not in sources:  # the map's own imagery
        raise KeyError(f"no source for {datasets[0].name!r}; sources name {sorted(sources)}")
    for ds in b.datasets:
        if sources is not None and ds.name in sources:
            ds.attach(sources[ds.name])
    return b


def class_band(dst, band: int, classes: list[str], colors: list[str] | None) -> None:
    from dira import render

    dst.set_band_description(
        band, "class code: " + ", ".join(f"{i} {n}" for i, n in enumerate(classes))
    )
    pal = render.palette(classes, colors)
    dst.write_colormap(
        band, {i: tuple(int(v) for v in pal[i]) + (255,) for i in range(len(classes))}
    )


def write_codes(path: Path, code: np.ndarray, conf: np.ndarray, crs, transform, meta: dict) -> Path:
    """Band 1 the class code with the palette as a colormap, band 2 the confidence in percent;
    255 is no data. A COG, written beside and moved into place."""
    import rasterio

    classes = meta["classes"]
    tmp = part_path(path)
    profile = dict(
        driver="COG",
        width=code.shape[1],
        height=code.shape[0],
        count=2,
        dtype="uint8",
        nodata=NODATA,
        crs=crs,
        transform=transform,
        BLOCKSIZE=256,
        COMPRESS="DEFLATE",
        OVERVIEW_RESAMPLING="NEAREST",
    )
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(code, 1)
        dst.write(conf, 2)
        class_band(dst, 1, classes, meta.get("colors") or None)
        dst.set_band_description(2, "confidence of the mapped class, percent")
        dst.update_tags(classes=json.dumps(classes), iteration=str(meta.get("iteration", "")))
    os.replace(tmp, path)
    return path


def predict_box(b: Bundle, r0: int, c0: int, r1: int, c1: int, rows: int = ROWS):
    """(code, confidence) uint8 grids of a box of units: every valid unit mapped and despeckled
    as the loop's map is, NODATA elsewhere."""
    ds = b.datasets[0]
    side, k = int(ds.side), len(b.meta["classes"])
    h_all, w = r1 - r0, c1 - c0
    code = np.full((h_all, w), NODATA, dtype=np.uint8)
    conf = np.full((h_all, w), NODATA, dtype=np.uint8)
    cols = np.arange(c0 - 1, c1 + 1, dtype=np.int64)
    for a in range(r0, r1, rows):
        e = min(a + rows, r1)
        h = e - a
        X = b.encoder.encode_box(a - 1, c0 - 1, h + 2, w + 2)
        P = b.model.predict_proba(X)
        cls = P.argmax(1).reshape(h + 2, w + 2)
        pmax = P.max(1).reshape(h + 2, w + 2)
        rr = np.arange(a - 1, e + 1, dtype=np.int64)
        inside = ((rr >= 0) & (rr < side))[:, None] & ((cols >= 0) & (cols < side))[None, :]
        ids = rr[:, None] * side + cols[None, :]
        ok = inside.ravel().copy()
        ok[ok] = ds.valid_at(ids.ravel()[ok])
        cls = np.where(ok.reshape(cls.shape), cls, -1)
        fixed = lone_fix(cls, k)
        good = fixed >= 0
        code[a - r0 : e - r0] = np.where(good, fixed, NODATA)
        conf[a - r0 : e - r0] = np.where(good, np.round(pmax[1:-1, 1:-1] * 100), NODATA)
    return code, conf


def predict_tiles(
    b: Bundle, tiles: list[str] | None, out_dir: Path, rows: int = ROWS, skip_done: bool = True
) -> list[Path]:
    """`<tile>.tif` under `out_dir` for each of `tiles` (default: every arrived tile)."""
    from rasterio.transform import Affine

    ds = b.datasets[0]
    ds.refresh(force=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tiles is None:
        tiles = ds.arrived_tiles()
    out = []
    for tid in tiles:
        path = out_dir / f"{tid}.tif"
        if skip_done and path.exists():
            out.append(path)
            continue
        r0, c0, r1, c1 = ds.own_box(tid)
        code, conf = predict_box(b, r0, c0, r1, c1, rows)
        transform = ds.unit_transform * Affine.translation(c0, r0)
        out.append(write_codes(path, code, conf, ds.crs, transform, b.meta))
    return out
