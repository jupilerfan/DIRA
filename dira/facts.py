# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Facts about imagery for `inspect`: what each file or Zarr store holds, read from its header.
No reader, no grid and no suggestion: the user's Dataset decides how to read the imagery."""

from __future__ import annotations

import glob
import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import takewhile
from pathlib import Path

from dira.dataset import IO_LOCK

RASTER = {".tif", ".tiff", ".vrt", ".jp2", ".nc"}
ZARR = ("zarr.json", ".zgroup", ".zarray", ".zmetadata")  # the metadata of Zarr v3 and v2
LISTED = 20  # files described in full; the rest only count
DIM_LIMIT = 12  # keep a full year of monthly dates


def is_zarr(path: Path) -> bool:
    """A Zarr store: a folder of chunks that GDAL reads as one image, or as one per array."""
    return path.is_dir() and any((path / name).is_file() for name in ZARR)


def files(path: Path) -> Iterator[Path]:
    """The raster files and Zarr stores of a file, a folder (searched recursively) or a glob
    pattern, but none inside a store; `{id}` in a pattern matches anything."""
    text = str(path).replace("{id}", "*")
    if magic(text):
        root = Path(*takewhile(lambda part: not magic(part), Path(text).parts))
        if is_zarr(root) or any(map(is_zarr, root.absolute().parents)):
            return iter(())
        hits = (p for p in matches(text) if p.is_file() or is_zarr(p))
        return (p for p in hits if not in_store(p, root))
    if path.is_dir() and not is_zarr(path):
        return in_folder(path)
    return iter([path] if path.exists() else [])


def magic(text: str) -> bool:
    return any(c in text for c in "*?[")


def in_store(path: Path, root: Path) -> bool:
    """Whether a folder below `root` and above `path` is a Zarr store."""
    between = max(len(path.parts) - len(root.parts) - 1, 0)
    return any(is_zarr(p) for p in path.parents[:between])


def matches(pattern: str) -> Iterator[Path]:
    """What glob matches, but `**` walks no Zarr store: a store can hold many chunk folders."""
    parts = Path(pattern).parts
    if "**" not in parts:
        yield from map(Path, glob.iglob(pattern))
        return
    at = parts.index("**")
    for base in glob.iglob(str(Path(*parts[:at]))):
        if at + 1 == len(parts) and Path(base).is_dir():  # a final ** matches the folder too
            yield Path(base)
        for root, dirs, names in Path(base).walk(follow_symlinks=True):
            shown = [n for n in [*dirs, *names] if not n.startswith(".")]
            dirs[:] = [d for d in dirs if not d.startswith(".") and not is_zarr(root / d)]
            if at + 1 < len(parts):  # glob the rest of the pattern in each folder ** reaches
                yield from matches(str(Path(glob.escape(str(root)), *parts[at + 1 :])))
            else:  # and everything below
                yield from (root / n for n in shown)


def in_folder(folder: Path) -> Iterator[Path]:
    for root, dirs, names in folder.walk():
        stores = [d for d in dirs if is_zarr(root / d)]
        dirs[:] = [d for d in dirs if d not in stores]  # a store's chunks are not images
        yield from (root / d for d in stores)
        for p in (root / n for n in names):  # a symlink to a folder is a name here
            if (p.suffix.lower() in RASTER and p.is_file()) or is_zarr(p):
                yield p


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
