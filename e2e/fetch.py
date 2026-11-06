# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Cut a random box out of a staged case on blob storage: the imagery the run maps and the truth
only the report reads. $DIRA_E2E_BLOB is the folder of staged cases, $DIRA_E2E_SAS a read SAS.
GDAL prints failing URLs, SAS and all, so every message from here goes through `redact`."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

from e2e.cases import Case

GDAL = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="1",
    CPL_LOG=os.devnull,  # GDAL's own error printer: it would print the URL
)
NODATA = 255
THREADS = 16  # band groups read at once: one stack is 160 planes


def redact(text: str) -> str:
    sas = os.environ.get("DIRA_E2E_SAS", "").lstrip("?")
    if sas:
        text = text.replace(sas, "<SAS>")
    return re.sub(r"sig=[^&\s\"'\\]+", "sig=<redacted>", text)


class _Redact(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), None
        return True


for _name in ("rasterio", "rasterio._env", "rasterio._err", "rasterio._base", "rasterio._io"):
    logging.getLogger(_name).addFilter(_Redact())


def read_json(path: str):
    url = blob(path).removeprefix("/vsicurl/")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:  # nosec B310: an https blob URL
            return json.load(r)
    except OSError as e:
        raise RuntimeError(f"cannot read {path}: {redact(str(e))}") from None


def blob(path: str) -> str:
    base = os.environ["DIRA_E2E_BLOB"].rstrip("/")
    return f"/vsicurl/{base}/{path}?{os.environ['DIRA_E2E_SAS'].lstrip('?')}"


def _open(path: str):
    try:
        return rasterio.open(blob(path))
    except rasterio.errors.RasterioIOError as e:
        raise RuntimeError(f"cannot read {path}: {redact(str(e))}") from None


def read_window(path: str, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, dict]:
    with rasterio.Env(**GDAL), _open(path) as src:
        win = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        chunks = np.array_split(np.arange(1, src.count + 1), min(THREADS, src.count))

        def part(idx) -> np.ndarray:
            with rasterio.Env(**GDAL), _open(path) as s:
                return s.read([int(i) for i in idx], window=win)

        try:
            with ThreadPoolExecutor(len(chunks)) as pool:
                arr = np.concatenate(list(pool.map(part, chunks)))
        except rasterio.errors.RasterioIOError as e:
            raise RuntimeError(f"cannot read {path}: {redact(str(e))}") from None
        profile = src.profile | {
            "transform": src.window_transform(win),
            "width": int(win.width),
            "height": int(win.height),
            "descriptions": src.descriptions,
            "tags": src.tags(),
        }
        return arr, profile


def truth_grid(source: str) -> tuple[tuple[float, float, float, float], float]:
    with rasterio.Env(**GDAL), _open(f"{source}/truth/truth.tif") as src:
        return tuple(src.bounds), float(src.res[0])


def to_classes(truth: np.ndarray, case: Case) -> np.ndarray:
    out = np.full(truth.shape, NODATA, np.uint8)
    if case.other is not None:
        out[~np.isin(truth, case.skip)] = case.other
    for code, k in case.codes.items():
        out[truth == code] = k
    return out


def enough_classes(cls: np.ndarray, case: Case, min_share: float = 0.01) -> bool:
    valid = cls[cls != NODATA]
    if valid.size < 0.9 * cls.size:
        return False
    shares = np.bincount(valid.ravel(), minlength=len(case.classes)) / valid.size
    return int((shares >= min_share).sum()) >= min(3, len(case.classes))


def pick_box(case: Case, seed: int) -> tuple[str, tuple[float, float, float, float]]:
    """A source and a box inside its truth, holding 3 classes or more (all, if fewer)."""
    rng = random.Random(seed)
    for _ in range(8):
        source = rng.choice(case.sources)
        (left, bottom, right, top), res = truth_grid(source)
        x0 = left + res * rng.randrange(int((right - left - case.box_m) / res))
        y0 = bottom + res * rng.randrange(int((top - bottom - case.box_m) / res))
        box = (x0, y0, x0 + case.box_m, y0 + case.box_m)
        truth, _ = read_window(f"{source}/truth/truth.tif", box)
        if enough_classes(to_classes(truth[0], case), case):
            return source, box
    raise RuntimeError(f"seed {seed}: no box with enough classes in 8 draws")


def dequantize(q: np.ndarray) -> np.ndarray:
    """The staged S2 composites: reflectance x 1e4 = (q - 1) / 254 * 10000, 0 no data."""
    dn = np.round((q.astype(np.float32) - 1.0) / 254.0 * 10000.0)
    return np.where(q == 0, 0, dn).astype(np.uint16)


def _write(path: Path, arr: np.ndarray, profile: dict, descriptions=None, tags=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = ("crs", "transform", "width", "height", "nodata")
    meta = {k: profile.get(k) for k in keep} | dict(
        driver="GTiff",
        count=arr.shape[0],
        dtype=arr.dtype.name,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    )
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(arr)
        for i, d in enumerate(descriptions or []):
            if d:
                dst.set_band_description(i + 1, d)
        if tags:
            dst.update_tags(**tags)


def crop(case: Case, source: str, box: tuple[float, float, float, float], out: Path) -> dict:
    """data/imagery.tif and truth/truth.tif (class indexes, 255 no data) for `box`."""
    img, prof = read_window(f"{source}/{case.stack}", box)
    tags = None
    if case.dequantize:
        img = dequantize(img)
        prof["nodata"] = 0
        t = prof["tags"]
        bands = [b.lower() for b in json.loads(t["bands"])]
        spans = {
            w["key"]: f"{w['dt_start']}/{w['dt_end']}" for w in read_json(f"{source}/biweeks.json")
        }
        times = [spans[k] for k in json.loads(t["biweeks"])]  # ISO intervals, as DIRA wants
        tags = {"times": json.dumps(times), "bands": json.dumps(bands)}
    _write(out / "data" / "imagery.tif", img, prof, prof["descriptions"], tags)
    truth, tprof = read_window(f"{source}/truth/truth.tif", box)
    t = to_classes(truth[0], case)[None]
    _write(out / "truth" / "truth.tif", t, tprof | {"nodata": NODATA})  # class 0 is valid
    return {"source": source, "crs": str(prof["crs"]), "bounds": [round(v, 1) for v in box]}
