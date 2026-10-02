# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Large-scale prediction over a tiled grid: a run's fitted model and encoder saved as a bundle
that any machine loads without the run, and `predict_tiles`, which maps every unit of whole
tiles, strip by strip, into one class and confidence COG per tile on the run's unit grid.

    python -m dira.predict BUNDLE --tiles sentinel2='cells/{id}/s2.tif' --out predictions \\
        [--shard 0/4]
"""

from __future__ import annotations

import argparse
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

    @property
    def datasets(self) -> list:
        from dira.tiles import sources_of

        return sources_of(self.encoder)


def versions() -> dict:
    import sklearn

    import dira

    return {"dira": dira.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__}


def save_bundle(project, t: int | None = None, out: Path | None = None) -> Path:
    """The run's model of iteration `t` (default: the last trained), its encoder and
    pipeline.py under `out` (default: the iteration's `bundle/`)."""
    from dira import train
    from dira.tiles import sources_of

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
    (out / "encoder.pkl").write_bytes(pickle.dumps(pipeline.encoder))
    (out / "pipeline.py").write_bytes((project.root / "pipeline.py").read_bytes())
    ds = pipeline.dataset
    meta = {
        "name": project.meta["name"],
        "iteration": int(t),
        "classes": list(pipeline.classes),
        "colors": list(pipeline.colors),
        "grid": ds.grid_spec(),
        "datasets": [d.name for d in sources_of(pipeline.encoder)],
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
    encoder = pickle.loads((path / "encoder.pkl").read_bytes())  # nosec B301
    model = pickle.loads((path / "model.pkl").read_bytes())  # nosec B301
    b = Bundle(encoder, model, meta)
    for ds in b.datasets:
        if sources is None or ds.name not in sources:
            raise KeyError(f"no tile source for dataset {ds.name}")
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
        X = b.encoder.encode_block(a - 1, c0 - 1, h + 2, w + 2)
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
        tiles = [t.id for t in ds.tile_source.tiles() if t.version is not None]
    out = []
    for tid in tiles:
        path = out_dir / f"{tid}.tif"
        if skip_done and path.exists():
            out.append(path)
            continue
        r0, c0, r1, c1 = ds.tile_units(tid)
        code, conf = predict_box(b, r0, c0, r1, c1, rows)
        transform = ds.unit_transform * Affine.translation(c0, r0)
        out.append(write_codes(path, code, conf, ds.crs, transform, b.meta))
    return out


def shard(items: list[str], spec: str | None) -> list[str]:
    """Every n-th item from the i-th, for `spec` "i/n"."""
    if not spec:
        return items
    i, n = (int(x) for x in spec.split("/"))
    return items[i::n]


def main(argv: list[str] | None = None) -> int:
    from dira.tiles import FolderTiles

    ap = argparse.ArgumentParser(
        prog="python -m dira.predict",
        description="Map whole tiles with a saved bundle. A bundle holds code that runs on load: "
        "use only bundles you trust.",
    )
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--tiles", action="append", required=True, help="DATASET=DIR or {id} pattern")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="comma-separated tile ids")
    ap.add_argument("--shard", default="", help="i/n: every n-th tile from the i-th")
    a = ap.parse_args(argv)
    sources = {k: FolderTiles(v) for k, v in (s.split("=", 1) for s in a.tiles)}
    b = load_bundle(a.bundle, sources)
    primary = sources[b.datasets[0].name]
    ids = a.only.split(",") if a.only else [t.id for t in primary.tiles() if t.version]
    done = predict_tiles(b, shard(sorted(ids), a.shard), a.out)
    print(json.dumps({"tiles": len(done), "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
