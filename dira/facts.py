# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Facts about imagery for `inspect`: what each file or Zarr store holds, read from its header.
No reader, no grid and no suggestion: the user's Dataset decides how to read the imagery."""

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

RASTER = {".tif", ".tiff", ".vrt", ".jp2", ".nc"}
ZARR = ("zarr.json", ".zgroup", ".zarray", ".zmetadata")  # the metadata of Zarr v3 and v2
LISTED = 20  # files described in full; the rest only count
DIM_LIMIT = 12  # keep a full year of monthly dates
SCAN_HEAD = 64  # maximum entries examined to recognize a store, even with flat chunk keys


def has_metadata(folder: Path) -> bool:
    return any(os.path.isfile(folder / name) for name in ZARR)


def magic(part: str) -> bool:
    return any(c in part for c in "*?[")


def listing(folder: Path, parts: set[str]) -> Sequence[os.DirEntry[str] | Path] | None:
    """Candidate entries; None means the folder itself is a Zarr store."""
    try:
        with os.scandir(folder) as entries:
            # Small directories need only the listing. In large ones probe the marker names
            # directly, so a flat Zarr store never has to enumerate all its chunks.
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
    # A literal such as */s2.tif needs no full listing, even in a search-only directory.
    return [folder / part for part in parts if not magic(part)]


def files(path: Path) -> Iterator[Path]:
    """The raster files and Zarr stores of a file, a folder (searched recursively) or a glob
    pattern, but none inside a store; `{id}` in a pattern matches anything."""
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
    """**/x can match here as x, or below the next directory as **/x."""
    for parts in patterns:
        for i, part in enumerate(parts):
            yield parts[i:]
            if part != "**":
                break


def suffixes(name: str, choices: list[tuple[str, ...]], hidden: bool) -> Iterator[tuple[str, ...]]:
    """The parts of each matching pattern still to match after this entry."""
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
        if entries is None:  # an empty suffix matches the store itself, never its contents
            yield from (folder for parts in patterns if not parts)
            continue
        for entry in entries:
            tails = list(suffixes(entry.name, choices, hidden=folder_search))
            if not tails:
                continue
            path = Path(entry)
            try:
                if entry.is_dir():
                    if folder_search and entry.is_symlink():  # report linked stores, don't recurse
                        tails = [tail for tail in tails if not tail]
                    pending.append((path, tails))
                elif (
                    () in tails
                    and (not folder_search or path.suffix.lower() in RASTER)
                    and entry.is_file()
                ):
                    yield from (path for tail in tails if not tail)
            except OSError:  # e.g. a symlink whose target is inaccessible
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
    """The dimensions GDAL spreads over the bands of an N-D array, such as a Zarr array over
    (time, band, y, x): slowest first, each with its values in band order and their unit."""
    out: dict[str, dict] = {}
    if src.driver == "netCDF":
        tags = src.tags()
        for name in filter(None, tags.get("NETCDF_DIM_EXTRA", "").strip("{}").split(",")):
            key = f"NETCDF_DIM_{name}"
            if values := tags.get(f"{key}_VALUES"):
                coords = values.strip("{}").split(",")
            else:  # without a coordinate variable, GDAL gives each band its dimension index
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
    """A file, a Zarr store or a GDAL subdataset name, such as one array of a store."""
    import rasterio
    from rasterio.warp import transform_bounds

    netcdf = str(path).lower().startswith("netcdf:") or Path(path).suffix.lower() in {
        ".nc",
        ".nc4",
        ".cdf",
        ".netcdf",
    }
    guard = IO_LOCK if netcdf else nullcontext()  # serialize with dataset reads, not just inspect
    with guard, rasterio.open(path) as src:
        if not src.count:  # a Zarr group or netCDF file of several arrays: one subdataset each
            if not src.subdatasets:  # e.g. GDAL before 3.13 skips sharded Zarr arrays
                raise ValueError(f"GDAL {rasterio.__gdal_version__} finds no array it can read")
            return {"path": str(path), "subdatasets": sorted(src.subdatasets)}
        wgs84 = None
        if src.crs is not None:
            wgs84 = [round(v, 5) for v in transform_bounds(src.crs, "EPSG:4326", *src.bounds)]
        tags = {k: v[:200] for k, v in src.tags().items() if not k.startswith("AREA_OR_POINT")}
        # a store's size would take listing every chunk
        size = path.stat().st_size if isinstance(path, Path) and path.is_file() else None
        return {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "crs": str(src.crs) if src.crs is not None else None,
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
    """The files and Zarr stores behind `paths`: the first `LISTED` described, every one counted,
    and their WGS84 bounds together (from the described files). A store or file of several
    arrays is followed by its arrays, described like files under their GDAL subdataset names."""
    found: list[Path] = []
    empty = []
    for p in paths:
        hits = sorted(files(p))
        found += hits
        if not hits:
            empty.append(str(p))
    with ThreadPoolExecutor(8) as ex:  # headers on a network mount take a round trip each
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
    except Exception as exc:  # a file the header reader cannot open is a fact too
        return {"error": f"{path}: {type(exc).__name__}: {exc}"}
