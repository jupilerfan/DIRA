# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""One GeoTIFF as a square grid of units: the dataset the default pipeline reads, the tiled and
overviewed copy it reads from, and the facts `inspect` reports before a run.

The GeoTIFF is static (one plane per band) or a time-major stack: T time steps x B bands, plane
`t * B + b + 1`, named "{time}_{band}" in the band descriptions or listed in the tags `times`
(or `biweeks`, or `windows`) and `bands`. A stack gives the dataset a `times` axis, so the
`read` tool serves per-step tables, statistics over time, and images at chosen steps."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import transform as reproject_points
from rasterio.windows import Window

from dira import config
from dira.core import part_path
from dira.dataset import Dataset, iso_time

COG = {
    "driver": "COG",
    "BLOCKSIZE": 256,
    "NUM_THREADS": "ALL_CPUS",
    "BIGTIFF": "IF_SAFER",
    "OVERVIEW_RESAMPLING": "AVERAGE",
}
CODECS = ({"COMPRESS": "ZSTD", "LEVEL": 9, "PREDICTOR": 2}, {"COMPRESS": "DEFLATE", "PREDICTOR": 2})
UNIT_PX_MIN, UNIT_PX_MAX = 1, 64
BLOCK_UNITS_MIN, BLOCK_UNITS_MAX = 8, 32
MIN_SIDE = 16
MAX_UNITS = 4_000_000
VALID_SHARE = 0.5
STRETCH_PX = 512
ROWS_PER_WRITE = 1024
PIXEL_STATS = 3  # features per plane from the pixel encoder: mean, std, neighbour mean
SUGGEST = {"labelers": 9, "max_iters": 5, "iters_per_epoch": config.epoch_for(5)}
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dira" / "cog"


@dataclass(frozen=True)
class Grid:
    unit_px: int
    side: int
    blocks_side: int
    block_units: int
    h_units: int  # unit rows with imagery; the rest of the square is padding
    w_units: int

    @property
    def n_units(self) -> int:
        return self.side * self.side

    @property
    def n_blocks(self) -> int:
        return self.blocks_side * self.blocks_side


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def is_geographic(src) -> bool:
    return src.crs is not None and src.crs.is_geographic


def is_tiled(src) -> bool:
    return bool(src.profile.get("tiled")) or src.block_shapes[0][1] < src.width


def needs_prepare(src) -> bool:
    return is_geographic(src) or not is_tiled(src) or not src.overviews(1)


def res_m(src) -> float:
    if src.crs is None:
        return 1.0
    if not is_geographic(src):
        return float(abs(src.res[0]))
    lat = (src.bounds.bottom + src.bounds.top) / 2
    return float((abs(src.res[0]) * math.cos(math.radians(lat)) + abs(src.res[1])) / 2 * 111_320)


def center_lonlat(src) -> tuple[float, float]:
    from rasterio.warp import transform

    x, y = (src.bounds.left + src.bounds.right) / 2, (src.bounds.bottom + src.bounds.top) / 2
    lon, lat = transform(src.crs, "EPSG:4326", [x], [y])
    return float(lon[0]), float(lat[0])


def _write_cog(src, out: Path) -> None:
    from rasterio.vrt import WarpedVRT

    geo = is_geographic(src)
    nodata = src.nodata
    if geo and nodata is None:
        nodata = 0
        warnings.warn(f"{out.name}: reprojected corners take nodata 0", stacklevel=2)
    ctx = (
        WarpedVRT(src, crs=f"EPSG:{utm_epsg(*center_lonlat(src))}", resampling=Resampling.bilinear)
        if geo
        else nullcontext(src)
    )
    tmp = part_path(out)
    with ctx as v:
        profile = COG | {
            "crs": v.crs,
            "transform": v.transform,
            "width": v.width,
            "height": v.height,
            "count": v.count,
            "dtype": v.dtypes[0],
            "nodata": nodata,
        }
        for codec in CODECS:
            try:
                with rasterio.open(tmp, "w", **profile, **codec) as dst:
                    for r0 in range(0, v.height, ROWS_PER_WRITE):
                        r1 = min(r0 + ROWS_PER_WRITE, v.height)
                        win = Window.from_slices((r0, r1), (0, v.width))
                        dst.write(v.read(window=win), window=win)
                    for i, d in enumerate(src.descriptions):
                        if d:
                            dst.set_band_description(i + 1, d)
                    dst.update_tags(**user_tags(src))
                break
            except Exception as exc:  # noqa: BLE001
                tmp.unlink(missing_ok=True)
                last = exc
        else:
            raise RuntimeError(f"could not write {out}: {last}")
    os.replace(tmp, out)


def source_id(image: Path) -> str:
    """A short fingerprint of the file at `image`: its resolved path, size and mtime, so two
    sources with one basename, or a replaced source, never share a prepared copy."""
    st = image.stat()
    key = f"{image.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:12]


def prepare(image: Path, cache_dir: Path | None = None) -> Path:
    """The path to read: `image` when it is already tiled with overviews in a projected CRS,
    else a COG copy under `cache_dir`, written once per source version."""
    image = Path(image)
    with rasterio.open(image) as src:
        if not needs_prepare(src):
            return image
        out = Path(cache_dir or DEFAULT_CACHE) / f"{image.stem}-{source_id(image)}.tif"
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_cog(src, out)
    return out


def unit_px_for(res: float, unit_m: float | None) -> int:
    """Pixels per unit; `None` means one pixel, the input's own resolution."""
    if unit_m is None:
        return 1
    return int(min(UNIT_PX_MAX, max(UNIT_PX_MIN, round(float(unit_m) / res))))


def block_units_for(side: int, block_units: int | None = None) -> int:
    """Units per block side. Given: clamped to [BLOCK_UNITS_MIN, side]. Automatic: the power of
    two at or below side / 4, within [BLOCK_UNITS_MIN, BLOCK_UNITS_MAX]."""
    if block_units is None:
        block_units = 2 ** int(math.floor(math.log2(max(side // 4, 1))))
        return min(BLOCK_UNITS_MAX, max(BLOCK_UNITS_MIN, block_units))
    return max(BLOCK_UNITS_MIN, min(block_units, side))


def block_units_from(block_m: float | None, unit_m: float) -> int | None:
    """A block width in meters as whole units; `None` keeps the automatic block."""
    return None if block_m is None else round(block_m / unit_m)


def units_side(width: int, height: int, unit_px: int) -> int:
    """Units along the image's longer side."""
    return max(math.ceil(height / unit_px), math.ceil(width / unit_px))


def side_for(side0: int, block_units: int) -> int:
    """Units per side of the grid: `side0` padded to whole blocks."""
    return math.ceil(side0 / block_units) * block_units


def grid_for(width: int, height: int, unit_px: int, block_units: int | None = None) -> Grid:
    h_units, w_units = math.ceil(height / unit_px), math.ceil(width / unit_px)
    side0 = max(h_units, w_units)
    if side0 < MIN_SIDE:
        raise ValueError(
            f"{side0} units per side is too few for a map: lower unit_m "
            f"(the image is {width} x {height} px)"
        )
    block_units = block_units_for(side0, block_units)
    side = side_for(side0, block_units)
    return Grid(unit_px, side, side // block_units, block_units, h_units, w_units)


def read_box(
    src, row0: int, col0: int, h: int, w: int, indexes: Sequence[int] | None = None, fill=0
) -> np.ndarray:
    """(bands, h, w) of `indexes` (default: all) from the top-left (row0, col0), `fill`
    outside the raster. A clipped plain window read is about ten times faster than rasterio's
    boundless read on big sparse files."""
    n = len(indexes) if indexes is not None else src.count
    r0, c0 = max(row0, 0), max(col0, 0)
    r1, c1 = min(row0 + h, src.height), min(col0 + w, src.width)
    out = np.full((n, h, w), fill, dtype=src.dtypes[0])
    if r1 > r0 and c1 > c0:
        win = Window.from_slices((r0, r1), (c0, c1))
        out[:, r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = src.read(indexes, window=win)
    return out


def valid_mask(src, grid: Grid, plane: int) -> np.ndarray | None:
    """Units with at least half their pixels imaged in `plane` (1-based); None when that is
    every unit. The share is over the unit's pixels inside the raster (a boundless mask read
    would come back as booleans, losing the share)."""
    h, w = grid.h_units, grid.w_units
    m = src.read_masks(plane, out_shape=(h, w), resampling=Resampling.average)
    ok = m >= 255 * VALID_SHARE
    if h == w == grid.side and bool(ok.all()):
        return None
    valid = np.zeros((grid.side, grid.side), dtype=bool)
    valid[:h, :w] = ok
    return valid.ravel()


def thumb_shape(src, n: int) -> tuple[int, int, int]:
    """`n` planes decimated to at most STRETCH_PX per side."""
    return (n, min(STRETCH_PX, src.height), min(STRETCH_PX, src.width))


def auto_stretch(src, indexes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    shape = thumb_shape(src, len(indexes))
    arr = src.read(list(indexes), out_shape=shape, resampling=Resampling.nearest, masked=True)
    return percentile_stretch(_nan_where_masked(arr))


def percentile_stretch(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) per plane of (C, H, W) values with NaN: the 2nd and 98th percentiles."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanpercentile(vals, 2, axis=(1, 2))
        hi = np.nanpercentile(vals, 98, axis=(1, 2))
    lo = np.nan_to_num(lo, nan=0.0)
    hi = np.nan_to_num(hi, nan=1.0)
    hi = np.where(hi > lo, hi, lo + 1.0)
    return lo.astype(np.float32), hi.astype(np.float32)


def slugs(descriptions: Sequence[str | None]) -> list[str]:
    """Band names from descriptions: letters, digits and underscores, lower case; `b{i}` when a
    description is empty or does not start with a letter, or for all when they collide."""
    names = []
    for i, d in enumerate(descriptions):
        n = re.sub(r"[^0-9a-zA-Z_]+", "_", str(d or "")).strip("_").lower()
        if not n or not n[0].isalpha():
            n = f"b{i + 1}"
        names.append(n)
    if len(set(names)) != len(names):
        names = [f"b{i + 1}" for i in range(len(names))]
    return names


def band_names(src) -> list[str]:
    return slugs(src.descriptions)


def canonical(
    names: list[str], descs: list[str], cls: type[RasterDataset], given: bool
) -> list[str]:
    """`names` as keys of `cls.all_bands`. A plain RasterDataset keeps them. A source class maps
    each through `cls.aliases`; a file without descriptions and exactly the declared bands takes
    the declared order; anything else names the strangers and the accepted names."""
    if cls.all_bands is None:
        return names
    known = list(cls.all_bands)
    if not given and not any(descs):
        if len(names) == len(known):
            return known
        raise ValueError(
            f"{cls.__name__}: {len(names)} planes and no band descriptions; pass bands=[...] "
            f"from {known}"
        )
    out = [cls.aliases.get(n, n) for n in names]
    strange = [n for n, c in zip(names, out) if c not in known]
    if strange:
        raise ValueError(
            f"{cls.__name__} does not know bands {strange}; it knows {known} and aliases "
            f"{sorted(cls.aliases)}"
        )
    if len(set(out)) != len(out):
        raise ValueError(f"{cls.__name__}: two planes map to one band in {out}")
    return out


def per_band(value, names: list[str], default: float) -> np.ndarray:
    """(B,) float32 of a scalar or a name -> value mapping, `default` for names it lacks."""
    if isinstance(value, dict):
        vals = [float(value.get(n, default)) for n in names]
    else:
        vals = [float(value)] * len(names)
    return np.asarray(vals, dtype=np.float32)


def user_tags(src) -> dict[str, str]:
    """The dataset-level tags a writer set, without GDAL's own TIFFTAG_* entries."""
    return {k: str(v) for k, v in src.tags().items() if not str(k).startswith("TIFFTAG_")}


def stack_layout(
    descriptions: Sequence[str | None], tags: dict | None = None
) -> tuple[list[str], list[str]] | None:
    """`(times, bands)` of a time-major stack, or None for a static image. Tags `times` (or
    `biweeks`, or `windows`) and `bands`, JSON or comma-separated, decide when they
    multiply to the plane count; else the descriptions must read "{time}_{band}": for some B
    dividing the count into T >= 2 blocks, each block of B shares a time prefix and the band
    parts left over repeat block after block."""
    n = len(descriptions)
    for key in ("times", "biweeks", "windows"):
        try:
            times, bands = names_tag((tags or {})[key]), names_tag((tags or {})["bands"])
        except (KeyError, TypeError):
            continue
        ok = isinstance(times, list) and isinstance(bands, list) and len(times) >= 2
        if ok and len(times) * len(bands) == n and len(set(map(str, bands))) == len(bands):
            return [str(t) for t in times], [str(b) for b in bands]
    parts = [str(d or "").split("_") for d in descriptions]
    if n < 2 or any(not all(p) for p in parts):
        return None
    for b in range(1, n // 2 + 1):
        if n % b == 0 and (layout := _split_layout(parts, b)):
            return layout
    return None


def names_tag(value: str):
    """A tag listing names: a JSON list, or comma-separated."""
    try:
        return json.loads(value)
    except ValueError:
        return value.split(",")


def dated(label) -> str | None:
    """`iso_time(label)`, or None when the label is no date."""
    try:
        return iso_time(str(label))
    except ValueError:
        return None


def qc_windows(value: str) -> dict:
    """A `qc` tag as {date: {...}}: a stack builder's own, or {"windows": {...}, ...}, keyed by
    the dates of the file's time labels."""
    try:
        out = json.loads(value)
    except ValueError:
        return {}
    if isinstance(out, dict) and isinstance(out.get("windows"), dict):
        out = out["windows"]
    if not isinstance(out, dict):
        return {}
    return {d: v for k, v in out.items() if (d := dated(k)) is not None}


def _common_prefix(parts: list[list[str]]) -> int:
    k = 0
    while all(len(p) > k + 1 and p[k] == parts[0][k] for p in parts):
        k += 1
    return k


def _split_layout(parts: list[list[str]], b: int) -> tuple[list[str], list[str]] | None:
    """`parts` as T blocks of B names: the time is each block's common prefix (for B = 1, what
    is left after the suffix all names share) and the bands must repeat in every block."""
    if b == 1:
        k = _common_prefix([p[::-1] for p in parts])
        return (["_".join(p[:-k]) for p in parts], ["_".join(parts[0][-k:])]) if k else None
    times, bands = [], None
    for row in range(len(parts) // b):
        block = parts[row * b : (row + 1) * b]
        k = _common_prefix(block)
        if k == 0:
            return None
        times.append("_".join(block[0][:k]))
        cols = ["_".join(p[k:]) for p in block]
        if bands is None:
            bands = cols
        elif cols != bands:
            return None
    return (times, bands) if bands and len(set(bands)) == b else None


def valid_shares(src, indexes: Sequence[int]) -> np.ndarray:
    """The imaged share of the raster in each of the `indexes` planes, from a decimated mask."""
    idx = list(indexes)
    m = src.read_masks(idx, out_shape=thumb_shape(src, len(idx)), resampling=Resampling.nearest)
    return (m > 0).mean(axis=(1, 2)).astype(np.float32)


def describe(
    src,
    unit_m: float,
    unit_px: int,
    names: list[str],
    true_color,
    user: str,
    times: Sequence[str] | None = None,
) -> str:
    res = res_m(src)
    w, h = src.width, src.height
    where = str(src.crs) if src.crs is not None else "no coordinate system, 1 m per pixel assumed"
    parts = [user.strip()] if user and user.strip() else []
    nb = len(names)
    what = f"{nb} band{'s' if nb != 1 else ''} ({', '.join(names)})"
    if times:
        what += f" x {len(times)} time steps ({times[0]} to {times[-1]})"
    parts.append(
        f"{what}, {res:g} m pixels, "
        f"{w} x {h} px ({w * res / 1000:.1f} x {h * res / 1000:.1f} km), {where}."
    )
    if true_color:
        parts.append(f"The default image is true color ({', '.join(true_color)}).")
    else:
        parts.append(f"The default image is grayscale ({names[0]}).")
    one = " (one pixel)" if unit_px == 1 else ""
    parts.append(f"The unit to label is a {unit_m:.4g} x {unit_m:.4g} m square{one}.")
    return " ".join(parts)


def _nan_where_masked(arr) -> np.ndarray:
    return np.ma.filled(arr.astype(np.float32), np.nan)


def resolve_layout(
    src, times: Sequence[str] | None, bands: Sequence[str] | None
) -> tuple[list[str] | None, list[str], list[str]]:
    """`(times, names, descriptions)` of the planes: `times` given (B = count / T) or detected,
    else static; band names given (B of them) or slugs of the first step's descriptions."""
    n = src.count
    found = stack_layout(src.descriptions, src.tags())
    if times:
        times = [str(t) for t in times]
        if n % len(times):
            raise ValueError(f"{n} planes do not split into {len(times)} time steps")
        b = n // len(times)
        descs = found[1] if found and len(found[0]) == len(times) else list(src.descriptions[:b])
        if len(times) == 1:
            times = None
    elif found:
        times, descs = found
    else:
        times, descs = None, list(src.descriptions)
    if bands:
        names = [str(x) for x in bands]
        if len(names) != len(descs):
            raise ValueError(f"{len(names)} band names for {len(descs)} bands")
    else:
        names = slugs(descs)
    dates = [iso_time(t) for t in times] if times else None
    return dates, names, [str(d or "") for d in descs]


class RasterDataset(Dataset):
    """One GeoTIFF as the dataset. A source class (`dira.Sentinel2`, say) subclasses this and
    declares what its bands mean; the constructor's keyword arguments override the declaration."""

    name = "image"
    all_bands: dict[str, str] | None = None  # canonical band -> one-line description
    aliases: dict[str, str] = {}  # slug of a file's band description -> canonical band
    true_color: tuple[str, str, str] | None = None  # default image; None: the first three bands
    stretch: tuple | str = "auto"  # (lo, hi) in `planes()` units, or "auto": percentiles
    scale: float | dict[str, float] = 1.0  # planes() = raw * scale + offset, per band or all
    offset: float | dict[str, float] = 0.0
    nodata: float | None = None  # None: the file's own
    blurb: str = ""  # the first sentence of the description when the user gives none
    unit_px: int  # pixels per unit side
    fill: int  # raw value read outside the raster

    def __init__(
        self,
        image: Path | str,
        unit_m: float | None = None,
        *,
        block_m: float | None = None,
        bands: Sequence[str] | None = None,
        times: Sequence[str] | None = None,
        true_color: Sequence[str] | None = None,
        description: str = "",
        stretch=None,
        cache_dir: Path | None = None,
        nodata: float | None = None,
    ):
        self.source = Path(image)
        self.path = prepare(self.source, cache_dir)
        self._src = None
        src = self.src
        self.crs, self.transform = src.crs, src.transform
        b = src.bounds
        self.bounds = (float(b.left), float(b.bottom), float(b.right), float(b.top))
        self.width, self.height = int(src.width), int(src.height)
        res = res_m(src)
        self.unit_px = unit_px_for(res, unit_m)
        self.unit_m = float(self.unit_px * res)
        names = self._layout(src, bands, times, true_color, nodata)
        self._view_t = int(self.choose_view())
        self.grid = grid_for(
            self.width, self.height, self.unit_px, block_units_from(block_m, self.unit_m)
        )
        self.side, self.blocks_side = self.grid.side, self.grid.blocks_side
        self.valid = valid_mask(src, self.grid, self.plane_index(self._view_t, 0))
        self.unit_transform = self.transform @ Affine.scale(self.unit_px)
        self._set_stretch(stretch)
        self.description = describe(
            src,
            self.unit_m,
            self.unit_px,
            names,
            self.true_color,
            description or self.blurb,
            self.times,
        )

    def _layout(self, src, bands, times, true_color, nodata) -> list[str]:
        """Nodata, the time axis, band names and meanings, scaling and true color of `src`;
        returns the band names."""
        nodata = type(self).nodata if nodata is None else nodata
        self.nodata = src.nodata if nodata is None else nodata
        self.fill = 0 if self.nodata is None or not np.isfinite(self.nodata) else int(self.nodata)
        self.times, names, descs = resolve_layout(src, times, bands)
        names = canonical(names, descs, type(self), bands is not None)
        self.n_bands = len(names)
        known = self.all_bands or {}
        self.bands = {n: known.get(n) or d or n for n, d in zip(names, descs)}
        self._scale = per_band(self.scale, names, 1.0)
        self._offset = per_band(self.offset, names, 0.0)
        self._scaled = bool((self._scale != 1).any() or (self._offset != 0).any())
        if true_color:
            rgb = [str(b) for b in true_color]
        else:
            rgb = list(type(self).true_color or (names[:3] if self.all_bands is None else ()))
        if len(rgb) != 3 or not set(rgb) <= set(names):
            if true_color:
                raise ValueError(f"true_color must name three of {names}")
            self.true_color = None
        else:
            self.true_color = (rgb[0], rgb[1], rgb[2])
        return names

    def _set_stretch(self, stretch) -> None:
        stretch = type(self).stretch if stretch is None else stretch
        if isinstance(stretch, str):
            self.stretch = self.stretch_for()
        else:
            self.stretch = (np.float32(stretch[0]), np.float32(stretch[1]))

    # ---- the time axis
    def plane_index(self, t: int, b: int) -> int:
        """The 1-based plane of band `b` at time step `t`; time-major by default."""
        return t * self.n_bands + b + 1

    def _indexes(self, t: int) -> list[int]:
        return [self.plane_index(t, b) for b in range(self.n_bands)]

    @cached_property
    def qc(self) -> dict:
        """Per-step quality a stack builder wrote as the JSON tag `qc`: {time: {"valid_frac":
        share of the box imaged, "n_scenes": scenes in the composite, ...}}, or
        {"windows": {time: ...}, ...}."""
        return qc_windows(user_tags(self.src).get("qc", "{}"))

    def _qc(self, key: str) -> list | None:
        vals = [self.qc.get(t, {}).get(key) for t in self.times or []]
        return None if not vals or any(v is None for v in vals) else vals

    def step_shares(self) -> Sequence[float]:
        """How much of the image each time step holds, 0 to 1: the `qc` tag's `valid_frac`,
        else the imaged share of the step's first band."""
        tagged = self._qc("valid_frac")
        if tagged is not None:
            return [float(v) for v in tagged]
        planes = [self.plane_index(t, 0) for t in self._rows(None)]
        return valid_shares(self.src, planes).tolist()

    def stretch_for(self) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) of the true-color bands (or the first band) in `planes()` units: the 2nd
        and 98th percentiles of a decimated read of the view step."""
        src, idx = self.src, self._indexes(self._view_t)
        shape = thumb_shape(src, len(idx))
        vals = self.planes_masked(
            src.read(idx, out_shape=shape, resampling=Resampling.nearest, masked=True)
        )
        names = list(self.bands)
        pos = [names.index(b) for b in self.true_color] if self.true_color else [0]
        return percentile_stretch(vals[pos])

    def choose_view(self) -> int:
        """The step images default to: the step a `view` dataset tag names, else the one with
        the highest share, the latest among ties."""
        view = dated(user_tags(self.src).get("view"))
        if view and self.times and view in self.times:
            return self.times.index(view)
        shares = np.asarray(self.step_shares(), dtype=np.float32)
        return int(np.flatnonzero(shares == shares.max())[-1])

    def _rows(self, times: Sequence[int] | None) -> list[int]:
        if times is not None:
            return [int(t) for t in times]
        return list(range(len(self.times))) if self.times else [0]

    @property
    def src(self):
        if self._src is None or self._src.closed:
            self._src = rasterio.open(self.path)
        return self._src

    def close(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None

    def planes(self, arr: np.ndarray) -> np.ndarray:
        """Raw planes (a multiple of B, time-major) to float32 in physical units: nodata to NaN,
        then `scale` and `offset` per band."""
        out = arr.astype(np.float32)
        if self.nodata is not None and np.isfinite(self.nodata):
            out[arr == self.nodata] = np.nan
        if self._scaled:
            k, rem = divmod(arr.shape[0], self.n_bands)
            if rem:
                raise ValueError(f"{arr.shape[0]} planes are not a multiple of {self.n_bands}")
            shape = (1, self.n_bands) + (1,) * (arr.ndim - 1)
            view = out.reshape((k, self.n_bands) + arr.shape[1:])
            view *= self._scale.reshape(shape)
            view += self._offset.reshape(shape)
        return out

    def planes_masked(self, arr: np.ma.MaskedArray) -> np.ndarray:
        """`planes` of a masked read, NaN where the mask is set."""
        out = self.planes(np.ma.getdata(arr))
        out[np.ma.getmaskarray(arr)] = np.nan
        return out

    def read(
        self,
        lon: float,
        lat: float,
        width_m: float,
        bands: Sequence[str] | None = None,
        times: Sequence[int] | None = None,
        px: int | None = None,
    ) -> np.ndarray:
        pos = self._band_positions(bands)
        steps = self._rows(times)
        xs, ys = reproject_points("EPSG:4326", self.crs, [float(lon)], [float(lat)])
        cx, cy = ~self.transform * (xs[0], ys[0])
        size = width_m * self.unit_px / self.unit_m
        if px is None:
            n = int(round(size))
            # at a unit center the square's rows and columns line up with the unit's pixels
            row0, col0 = (math.floor(c - n / 2 + 0.5 + 1e-6) for c in (cy, cx))
            out = self.window_planes(row0, col0, n, steps)
        else:
            r0, r1 = int(round(cy - size / 2)), int(round(cy + size / 2))
            c0, c1 = int(round(cx - size / 2)), int(round(cx + size / 2))
            out = self.resampled(r0, c0, r1, c1, int(px), steps)
        return out if pos is None else out[:, pos]

    def _band_positions(self, bands: Sequence[str] | None) -> list[int] | None:
        if bands is None:
            return None
        names = list(self.bands)
        unknown = [b for b in bands if b not in self.bands]
        if unknown:
            raise ValueError(f"{self.name} has no band {unknown[0]!r}; its bands are {names}")
        return [names.index(b) for b in bands]

    def read_px(
        self, row0: int, col0: int, h: int, w: int, indexes: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """(raw planes, covered) of an h x w pixel box: `indexes` (1-based) as stored, `fill`
        where no imagery lies, and the (h, w) mask of the pixels inside the imagery."""
        raw = read_box(self.src, row0, col0, h, w, indexes, fill=self.fill)
        r, c = np.arange(row0, row0 + h), np.arange(col0, col0 + w)
        covered = ((r >= 0) & (r < self.height))[:, None] & ((c >= 0) & (c < self.width))[None, :]
        return raw, covered

    def box(self, row0: int, col0: int, rows: int, cols: int) -> np.ndarray:
        """(planes, rows * unit_px, cols * unit_px) float32 of every plane over a box of units
        in physical units, NaN where there is no imagery."""
        px = self.unit_px
        n = len(self.times or [0]) * self.n_bands
        raw, covered = self.read_px(
            row0 * px, col0 * px, rows * px, cols * px, list(range(1, n + 1))
        )
        out = self.planes(raw)
        if not covered.all():
            out[:, ~covered] = np.nan
        return out

    def window_planes(
        self, row0: int, col0: int, size: int, times: Sequence[int] | None
    ) -> np.ndarray:
        steps = self._rows(times)
        idx = [i for t in steps for i in self._indexes(t)]
        raw, covered = self.read_px(row0, col0, size, size, idx)
        out = self.planes(raw).reshape(len(steps), self.n_bands, size, size)
        if not covered.all():
            out[:, :, ~covered] = np.nan
        return out

    def resampled(
        self, r0: int, c0: int, r1: int, c1: int, out_px: int, times: Sequence[int] | None
    ) -> np.ndarray:
        """(T, B, out_px, out_px) float32 of a pixel box, through the overviews."""
        src = self.src
        idx = [i for t in self._rows(times) for i in self._indexes(t)]
        canvas = np.full((len(idx), out_px, out_px), np.nan, dtype=np.float32)
        rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, self.height), max(c0, 0), min(c1, self.width)
        if rr1 > rr0 and cc1 > cc0 and r1 > r0 and c1 > c0:
            sy, sx = out_px / (r1 - r0), out_px / (c1 - c0)
            oy0, oy1 = int(round((rr0 - r0) * sy)), int(round((rr1 - r0) * sy))
            ox0, ox1 = int(round((cc0 - c0) * sx)), int(round((cc1 - c0) * sx))
            h, w = max(oy1 - oy0, 1), max(ox1 - ox0, 1)
            arr = src.read(
                idx,
                window=Window.from_slices((rr0, rr1), (cc0, cc1)),
                out_shape=(len(idx), h, w),
                resampling=Resampling.average,
                masked=True,
            )
            canvas[:, oy0 : oy0 + h, ox0 : ox0 + w] = self.planes_masked(arr)
        return canvas.reshape(-1, self.n_bands, out_px, out_px)

    def grid_shape(self) -> tuple[int, int]:
        return (self.grid.h_units, self.grid.w_units)


def inspect(image: Path | str, unit_m: float | None = None, block_m: float | None = None) -> dict:
    """Raster facts and a grid suggestion for the head agent's questionnaire. Without
    `unit_m` the unit is one pixel (`unit_source` "pixel"); with it, the unit it names
    ("given"). `block_m` names the block
    width ("given"); without it `block_units_for` picks one ("auto")."""
    from rasterio.warp import transform_bounds

    image = Path(image)
    if not image.exists():
        return {"path": str(image), "exists": False}
    with rasterio.open(image) as src:
        res = res_m(src)
        unit_px = unit_px_for(res, unit_m)
        source = "pixel" if unit_m is None else "given"
        unit = unit_px * res
        try:
            grid = grid_for(src.width, src.height, unit_px, block_units_from(block_m, unit))
            suggest: dict = {
                "unit_m": round(unit, 3),
                "unit_px": unit_px,
                "unit_source": source,
                "side": grid.side,
                "n_units": grid.n_units,
                "block_m": round(grid.block_units * unit, 3),
                "block_units": grid.block_units,
                "block_source": "auto" if block_m is None else "given",
                "n_blocks": grid.n_blocks,
                "padded_share": round(1 - grid.h_units * grid.w_units / grid.n_units, 3),
                **SUGGEST,
            }
        except ValueError as exc:
            suggest = {"error": str(exc), "unit_px": unit_px, **SUGGEST}
        times, names, _ = resolve_layout(src, None, None)
        stack_info = {"times": times, "bands": names, "n_times": len(times)} if times else None
        from dira import datasets

        found = datasets.detect(names, user_tags(src))
        suggest["dataset"] = found[0] if found else None
        if len(found) > 1:
            suggest["dataset_candidates"] = found
        crs = src.crs
        wgs84 = None
        if crs is not None:
            wgs84 = [round(v, 5) for v in transform_bounds(crs, "EPSG:4326", *src.bounds)]
        return {
            "path": str(image),
            "exists": True,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "crs": str(crs) if crs is not None else None,
            "epsg": crs.to_epsg() if crs is not None else None,
            "geographic": is_geographic(src),
            "res_m": round(res, 4),
            "bounds": list(src.bounds),
            "bounds_wgs84": wgs84,
            "nodata": src.nodata,
            "tiled": is_tiled(src),
            "overviews": list(src.overviews(1)),
            "bands": names,
            "descriptions": list(src.descriptions),
            "tags": {k: v[:200] for k, v in user_tags(src).items()},
            "stack": stack_info,
            "size_mb": round(image.stat().st_size / 1e6, 1),
            "needs_prepare": needs_prepare(src),
            "suggest": suggest,
        }
