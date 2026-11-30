# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path

from dira.dataset import IO_LOCK
from dira.layout import crs_text

RASTER = {".tif", ".tiff", ".vrt", ".jp2", ".nc"}
ZARR = ("zarr.json", ".zgroup", ".zarray", ".zmetadata")
LISTED = 20
DIM_LIMIT = 12
SCAN_HEAD = 64


def has_metadata(folder: Path) -> bool:
    return any(os.path.isfile(folder / name) for name in ZARR)


def magic(part: str) -> bool:
    return any(c in part for c in "*?[")


def listing(folder: Path, parts: set[str]) -> Sequence[os.DirEntry[str] | Path] | None:
    try:
        with os.scandir(folder) as entries:
            head = list(islice(entries, SCAN_HEAD))
            if any(e.name in ZARR and os.path.isfile(e.path) for e in head):
                return None
            if len(head) == SCAN_HEAD and has_metadata(folder):
                return None
            if not parts:
                return []
            if len(head) < SCAN_HEAD or any(map(magic, parts)):
                head.extend(entries)
                return [*head, folder / ".."] if ".." in parts else head
    except OSError:
        if has_metadata(folder):
            return None
    return [folder / part for part in parts if not magic(part)]


def files(path: Path) -> Iterator[Path]:
    parts = Path(str(path).replace("{id}", "*")).parts
    for i, part in enumerate(parts):
        if magic(part):
            root = Path(*parts[:i])
            if not any(map(has_metadata, root.absolute().parents)):
                yield from discover(root, [parts[i:]], folder_search=False)
            return
    if os.path.isdir(path):
        yield from discover(path, [(), ("**",)], folder_search=True)
    elif os.path.exists(path):
        yield path


def alternatives(patterns: list[tuple[str, ...]]) -> Iterator[tuple[str, ...]]:
    for parts in patterns:
        for i, part in enumerate(parts):
            yield parts[i:]
            if part != "**":
                break


def suffixes(name: str, choices: list[tuple[str, ...]], hidden: bool) -> Iterator[tuple[str, ...]]:
    for parts in choices:
        part = parts[0]
        if (name == ".." and part != "..") or (
            name.startswith(".") and not (hidden or part.startswith("."))
        ):
            continue
        if part == "**":
            yield parts
            if len(parts) == 1:
                yield ()
        elif fnmatchcase(name, part):
            yield parts[1:]


def discover(root: Path, patterns: list[tuple[str, ...]], *, folder_search: bool) -> Iterator[Path]:
    pending = [(root, patterns)]
    while pending:
        folder, patterns = pending.pop()
        choices = list(alternatives(patterns))
        entries = listing(folder, {p[0] for p in choices})
        if entries is None:
            yield from (folder for parts in patterns if not parts)
            continue
        for entry in entries:
            tails = list(suffixes(entry.name, choices, hidden=folder_search))
            if not tails:
                continue
            path = Path(entry)
            try:
                if entry.is_dir():
                    if folder_search and entry.is_symlink():
                        tails = [tail for tail in tails if not tail]
                    pending.append((path, tails))
                elif (
                    () in tails
                    and (not folder_search or path.suffix.lower() in RASTER)
                    and entry.is_file()
                ):
                    yield from (path for tail in tails if not tail)
            except OSError:
                continue


def res_m(src) -> float:
    if src.crs is None or not src.crs.is_geographic:
        return float(abs(src.res[0]))
    lat = (src.bounds.bottom + src.bounds.top) / 2
    return float((abs(src.res[0]) * math.cos(math.radians(lat)) + abs(src.res[1])) / 2 * 111_320)


def dim_summary(values: list[str], unit: str | None) -> dict:
    if len(values) <= DIM_LIMIT:
        return {"values": values, "unit": unit}
    return {"count": len(values), "first": values[:3], "last": values[-3:], "unit": unit}


def dims(src) -> dict:
    out: dict[str, dict] = {}
    if src.driver == "netCDF":
        tags = src.tags()
        for name in filter(None, tags.get("NETCDF_DIM_EXTRA", "").strip("{}").split(",")):
            key = f"NETCDF_DIM_{name}"
            if values := tags.get(f"{key}_VALUES"):
                coords = values.strip("{}").split(",")
            else:
                indices = (src.tags(b).get(key) for b in src.indexes)
                coords = list(dict.fromkeys(i for i in indices if i is not None))
            out[name] = dim_summary(coords, tags.get(f"{name}#units"))
        return out
    for b in src.indexes:
        tags = src.tags(b)
        for key, index in tags.items():
            if key.startswith("DIM_") and key.endswith("_INDEX"):
                name = key[4:-6]
                dim = out.setdefault(name, {"values": [], "unit": tags.get(f"DIM_{name}_UNIT")})
                if int(index) == len(dim["values"]):
                    dim["values"].append(tags.get(f"DIM_{name}_VALUE", index))
    return {name: dim_summary(d["values"], d["unit"]) for name, d in out.items()}


def describe(path: Path | str) -> dict:
    import rasterio
    from rasterio.warp import transform_bounds

    netcdf = str(path).lower().startswith("netcdf:") or Path(path).suffix.lower() in {
        ".nc",
        ".nc4",
        ".cdf",
        ".netcdf",
    }
    guard = IO_LOCK if netcdf else nullcontext()
    with guard, rasterio.open(path) as src:
        if not src.count:
            if not src.subdatasets:
                raise ValueError(f"GDAL {rasterio.__gdal_version__} finds no array it can read")
            return {"path": str(path), "subdatasets": sorted(src.subdatasets)}
        wgs84 = None
        if src.crs is not None:
            wgs84 = [round(v, 5) for v in transform_bounds(src.crs, "EPSG:4326", *src.bounds)]
        tags = {k: v[:200] for k, v in src.tags().items() if not k.startswith("AREA_OR_POINT")}
        size = path.stat().st_size if isinstance(path, Path) and path.is_file() else None
        return {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "crs": crs_text(src.crs) if src.crs is not None else None,
            "res_m": round(res_m(src), 4),
            "bounds": list(src.bounds),
            "bounds_wgs84": wgs84,
            "descriptions": list(src.descriptions),
            "tags": tags,
            "overviews": list(src.overviews(1)),
            "dims": dims(src),
            "size_mb": None if size is None else round(size / 1e6, 1),
        }


def union(boxes: list[list[float]]) -> list[float] | None:
    if not boxes:
        return None
    w, s, e, n = zip(*boxes)
    return [min(w), min(s), max(e), max(n)]


def inspect(paths: list[Path]) -> dict:
    found: list[Path] = []
    empty = []
    for p in paths:
        hits = sorted(files(p))
        found += hits
        if not hits:
            empty.append(str(p))
    with ThreadPoolExecutor(8) as ex:
        read = list(ex.map(_describe, found[:LISTED]))
        arrays = [name for d in read for name in d.get("subdatasets", [])]
        read += ex.map(_describe, arrays[:LISTED])
    described = [d for d in read if "error" not in d]
    return {
        "files": described,
        "n_files": len(found),
        "bounds_wgs84": union([f["bounds_wgs84"] for f in described if f.get("bounds_wgs84")]),
        "not_found": empty,
        "unreadable": [d["error"] for d in read if "error" in d],
    }


def _describe(path: Path | str) -> dict:
    try:
        return describe(path)
    except Exception as exc:
        return {"error": f"{path}: {type(exc).__name__}: {exc}"}
