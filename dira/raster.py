# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""One GeoTIFF as a square lattice of units: the dataset the default case reads, the tiled and
overviewed copy it reads from, and the facts `inspect` reports before a run.

The GeoTIFF is static (one plane per band) or a time-major stack: T time steps x B bands, plane
`t * B + b + 1`, named "{time}_{band}" in the band descriptions or listed in the JSON tags `times`
(or `biweeks`) and `bands`. A stack gives the dataset a `times` axis, so the `read` tool serves
per-step tables, statistics over time, and images at chosen steps."""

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
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window

from dira import config
from dira.core import part_path
from dira.dataset import read_clipped
from dira.lattice import LatticeDataset

COG = {
    "driver": "COG",
    "BLOCKSIZE": 256,
    "NUM_THREADS": "ALL_CPUS",
    "BIGTIFF": "IF_SAFER",
    "OVERVIEW_RESAMPLING": "AVERAGE",
}
CODECS = ({"COMPRESS": "ZSTD", "LEVEL": 9, "PREDICTOR": 2}, {"COMPRESS": "DEFLATE", "PREDICTOR": 2})
UNIT_PX_MIN, UNIT_PX_MAX = 1, 64
CELL_UNITS_MIN, CELL_UNITS_MAX = 8, 32
MIN_SIDE = 16
MAX_UNITS = 4_000_000
VALID_SHARE = 0.5
STRETCH_PX = 512
ROWS_PER_WRITE = 1024
PIXEL_STATS = 3  # features per plane from the pixel encoder: mean, std, neighbour mean
FEATURE_GB_WARN = 4.0  # the pixel encoder's feature file above this asks for a coarser unit
SUGGEST = {"labelers": 9, "max_iters": 5, "iters_per_epoch": config.epoch_for(5)}
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dira" / "cog"


@dataclass(frozen=True)
class Lattice:
    unit_px: int
    side: int
    cells_side: int
    cell_units: int
    h_units: int  # unit rows with imagery; the rest of the square is padding
    w_units: int

    @property
    def n_units(self) -> int:
        return self.side * self.side

    @property
    def n_cells(self) -> int:
        return self.cells_side * self.cells_side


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


def cell_units_for(side: int, cell_units: int | None = None) -> int:
    """Units per cell side. Given: clamped to [CELL_UNITS_MIN, side]. Automatic: the power of
    two at or below side / 4, within [CELL_UNITS_MIN, CELL_UNITS_MAX]."""
    if cell_units is None:
        cell_units = 2 ** int(math.floor(math.log2(max(side // 4, 1))))
        return min(CELL_UNITS_MAX, max(CELL_UNITS_MIN, cell_units))
    return max(CELL_UNITS_MIN, min(cell_units, side))


def cell_units_from(cell_m: float | None, unit_m: float) -> int | None:
    """A cell width in meters as whole units; `None` keeps the automatic cell."""
    return None if cell_m is None else round(cell_m / unit_m)


def units_side(width: int, height: int, unit_px: int) -> int:
    """Units along the image's longer side."""
    return max(math.ceil(height / unit_px), math.ceil(width / unit_px))


def side_for(side0: int, cell_units: int) -> int:
    """Units per side of the lattice: `side0` padded to whole cells."""
    return math.ceil(side0 / cell_units) * cell_units


def smallest_unit_px(width: int, height: int, res: float = 1.0, cell_m: float | None = None) -> int:
    """The finest unit whose lattice fits MAX_UNITS."""

    def fits(px: int) -> bool:
        side0 = units_side(width, height, px)
        cell_units = cell_units_for(side0, cell_units_from(cell_m, px * res))
        return side_for(side0, cell_units) ** 2 <= MAX_UNITS

    return next((px for px in range(1, UNIT_PX_MAX + 1) if fits(px)), UNIT_PX_MAX)


def lattice_for(width: int, height: int, unit_px: int, cell_units: int | None = None) -> Lattice:
    h_units, w_units = math.ceil(height / unit_px), math.ceil(width / unit_px)
    side0 = max(h_units, w_units)
    if side0 < MIN_SIDE:
        raise ValueError(
            f"{side0} units per side is too few for a map: lower unit_m "
            f"(the image is {width} x {height} px)"
        )
    cell_units = cell_units_for(side0, cell_units)
    side = side_for(side0, cell_units)
    if side * side > MAX_UNITS:
        raise ValueError(f"{side * side:,} units is too many: raise unit_m")
    return Lattice(unit_px, side, side // cell_units, cell_units, h_units, w_units)


def tables(lat: Lattice, transform: Affine) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """(cell id per unit, unit centres in CRS units, cells) of the lattice."""
    rows, cols = np.divmod(np.arange(lat.n_units), lat.side)
    cell_id = (rows // lat.cell_units) * lat.cells_side + cols // lat.cell_units
    px_x, px_y = (cols + 0.5) * lat.unit_px, (rows + 0.5) * lat.unit_px
    x = transform.c + transform.a * px_x + transform.b * px_y
    y = transform.f + transform.d * px_x + transform.e * px_y
    xy = np.stack([x, y], axis=1).astype(np.float32)
    cells = [
        {"id": r * lat.cells_side + c, "row": r, "col": c}
        for r in range(lat.cells_side)
        for c in range(lat.cells_side)
    ]
    return cell_id.astype(int), xy, cells


def valid_mask(src, lat: Lattice, plane: int) -> np.ndarray | None:
    """Units with at least half their pixels imaged in `plane` (1-based); None when that is
    every unit. The share is over the unit's pixels inside the raster (a boundless mask read
    would come back as booleans, losing the share)."""
    h, w = lat.h_units, lat.w_units
    m = src.read_masks(plane, out_shape=(h, w), resampling=Resampling.average)
    ok = m >= 255 * VALID_SHARE
    if h == w == lat.side and bool(ok.all()):
        return None
    valid = np.zeros((lat.side, lat.side), dtype=bool)
    valid[:h, :w] = ok
    return valid.ravel()


def thumb_shape(src, n: int) -> tuple[int, int, int]:
    """`n` planes decimated to at most STRETCH_PX per side."""
    return (n, min(STRETCH_PX, src.height), min(STRETCH_PX, src.width))


def auto_stretch(src, indexes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    shape = thumb_shape(src, len(indexes))
    arr = src.read(list(indexes), out_shape=shape, resampling=Resampling.nearest, masked=True)
    vals = _nan_where_masked(arr)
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


def user_tags(src) -> dict[str, str]:
    """The dataset-level tags a writer set, without GDAL's own TIFFTAG_* entries."""
    return {k: str(v) for k, v in src.tags().items() if not str(k).startswith("TIFFTAG_")}


def stack_layout(
    descriptions: Sequence[str | None], tags: dict | None = None
) -> tuple[list[str], list[str]] | None:
    """`(times, bands)` of a time-major stack, or None for a static image. JSON tags `times` (or
    `biweeks`) and `bands` decide when they multiply to the plane count; else the descriptions
    must read "{time}_{band}" with the same B band suffixes repeating for each of T >= 2 times."""
    n = len(descriptions)
    for key in ("times", "biweeks"):
        try:
            times = json.loads((tags or {})[key])
            bands = json.loads((tags or {})["bands"])
        except (KeyError, TypeError, ValueError):
            continue
        ok = isinstance(times, list) and isinstance(bands, list) and len(times) >= 2
        if ok and len(times) * len(bands) == n and len(set(map(str, bands))) == len(bands):
            return [str(t) for t in times], [str(b) for b in bands]
    parts = [str(d or "").rpartition("_") for d in descriptions]
    if n < 2 or any(not (pre and sep and suf) for pre, sep, suf in parts):
        return None
    suffixes = [suf for _, _, suf in parts]
    b = len(dict.fromkeys(suffixes))
    if b == n or n % b or suffixes != suffixes[:b] * (n // b):
        return None
    times = []
    for t in range(n // b):
        block = {pre for pre, _, _ in parts[t * b : (t + 1) * b]}
        if len(block) != 1:
            return None
        times.append(block.pop())
    return times, suffixes[:b]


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
    return times, names, [str(d or "") for d in descs]


class RasterDataset(LatticeDataset):
    name = "image"

    def __init__(
        self,
        image: Path | str,
        unit_m: float | None = None,
        *,
        cell_m: float | None = None,
        bands: Sequence[str] | None = None,
        times: Sequence[str] | None = None,
        true_color: Sequence[str] | None = None,
        description: str = "",
        stretch="auto",
        cache_dir: Path | None = None,
        nodata: float | None = None,
    ):
        self.source = Path(image)
        self.path = prepare(self.source, cache_dir)
        self._src = None
        src = self.src
        self.crs, self.transform = src.crs, src.transform
        self.width, self.height = int(src.width), int(src.height)
        res = res_m(src)
        self.unit_px = unit_px_for(res, unit_m)
        self.unit_m = float(self.unit_px * res)
        self.nodata = src.nodata if nodata is None else nodata
        self.fill = 0 if self.nodata is None or not np.isfinite(self.nodata) else int(self.nodata)
        self.times, names, descs = resolve_layout(src, times, bands)
        self.n_bands = len(names)
        self.bands = {n: (d or n) for n, d in zip(names, descs)}
        rgb = [str(b) for b in true_color] if true_color else names[:3]
        if len(rgb) != 3 or not set(rgb) <= set(names):
            if true_color:
                raise ValueError(f"true_color must name three of {names}")
            self.true_color = None
        else:
            self.true_color = (rgb[0], rgb[1], rgb[2])
        self._step_share = np.asarray(self.step_shares(), dtype=np.float32)
        self._view_t = int(self.choose_view())
        self.lat = lattice_for(
            self.width, self.height, self.unit_px, cell_units_from(cell_m, self.unit_m)
        )
        unit_cell, unit_xy, cells = tables(self.lat, self.transform)
        valid = valid_mask(src, self.lat, self.plane_index(self._view_t, 0))
        super().__init__(unit_cell, unit_xy, valid, cells, self.lat.side, self.lat.cells_side)
        if isinstance(stretch, str):
            self.stretch = auto_stretch(src, self.view_planes()[: 3 if self.true_color else 1])
        else:
            self.stretch = (np.float32(stretch[0]), np.float32(stretch[1]))
        self.description = describe(
            src, self.unit_m, self.unit_px, names, self.true_color, description, self.times
        )

    # ---- the time axis
    def plane_index(self, t: int, b: int) -> int:
        """The 1-based plane of band `b` at time step `t`; time-major by default."""
        return t * self.n_bands + b + 1

    def _indexes(self, t: int) -> list[int]:
        return [self.plane_index(t, b) for b in range(self.n_bands)]

    def view_planes(self) -> list[int]:
        """The view step's planes, true color first: what the stretch and DINOv2 read."""
        names = list(self.bands)
        first = [names.index(b) for b in (self.true_color or ())]
        order = first + [b for b in range(self.n_bands) if b not in first]
        return [self.plane_index(self._view_t, b) for b in order]

    def step_shares(self) -> Sequence[float]:
        """How much of the image each time step holds, 0 to 1: the imaged share of its first
        band. Subclasses with a quality tag return that instead."""
        planes = [self.plane_index(t, 0) for t in self._rows(None)]
        return valid_shares(self.src, planes).tolist()

    def choose_view(self) -> int:
        """The step images default to: the step a `view` dataset tag names, else the one with
        the highest share, the latest among ties."""
        view = user_tags(self.src).get("view")
        if view and self.times and view in self.times:
            return self.times.index(view)
        shares = self._step_share
        return int(np.flatnonzero(shares == shares.max())[-1])

    def view_time(self) -> int:
        return self._view_t

    def quality(self, unit: int) -> dict[str, list] | None:
        return {"valid": [round(float(v), 2) for v in self._step_share]} if self.times else None

    @property
    def src(self):
        if self._src is None or self._src.closed:
            self._src = rasterio.open(self.path)
        return self._src

    def src_for(self, t: int):
        return self.src

    def close(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None

    def planes(self, arr: np.ndarray) -> np.ndarray:
        out = arr.astype(np.float32)
        if self.nodata is not None and np.isfinite(self.nodata):
            out[arr == self.nodata] = np.nan
        return out

    def window_planes(self, row0: int, col0: int, size: int, steps: Sequence[int]) -> np.ndarray:
        idx = [i for t in steps for i in self._indexes(t)]
        raw = read_clipped(self.src, row0, col0, size, idx, fill=self.fill)
        out = self.planes(raw).reshape(len(steps), self.n_bands, size, size)
        r, c = np.arange(row0, row0 + size), np.arange(col0, col0 + size)
        outside = ((r < 0) | (r >= self.height))[:, None] | ((c < 0) | (c >= self.width))[None, :]
        if outside.any():
            out[:, :, outside] = np.nan
        return out

    def region(self, fx0, fy0, fx1, fy1, out_px: int, times: Sequence[int]) -> np.ndarray:
        n = self.side * self.unit_px
        r0, r1 = int(round(fy0 * n)), int(round(fy1 * n))
        c0, c1 = int(round(fx0 * n)), int(round(fx1 * n))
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
            vals = self.planes(np.ma.getdata(arr))
            vals[np.ma.getmaskarray(arr)] = np.nan
            canvas[:, oy0 : oy0 + h, ox0 : ox0 + w] = vals
        return canvas.reshape(-1, self.n_bands, out_px, out_px)

    def lonlat(self, unit: int) -> tuple[float, float] | None:
        return None if self.crs is None else super().lonlat(unit)

    def unit_transform(self) -> Affine:
        return self.transform @ Affine.scale(self.unit_px)

    def grid_shape(self) -> tuple[int, int]:
        return (self.lat.h_units, self.lat.w_units)


def inspect(image: Path | str, unit_m: float | None = None, cell_m: float | None = None) -> dict:
    """Raster facts and a lattice suggestion for the head agent's questionnaire. Without
    `unit_m` the unit is one pixel (`unit_source` "pixel"), or the finest unit whose lattice
    fits MAX_UNITS ("capped"); with it, the unit it names ("given"). `cell_m` names the cell
    width ("given"); without it `cell_units_for` picks one ("auto")."""
    from rasterio.warp import transform_bounds

    image = Path(image)
    if not image.exists():
        return {"path": str(image), "exists": False}
    with rasterio.open(image) as src:
        res = res_m(src)
        if unit_m is None:
            unit_px = smallest_unit_px(src.width, src.height, res, cell_m)
            source = "pixel" if unit_px == 1 else "capped"
        else:
            unit_px, source = unit_px_for(res, unit_m), "given"
        unit = unit_px * res
        try:
            lat = lattice_for(src.width, src.height, unit_px, cell_units_from(cell_m, unit))
            suggest: dict = {
                "unit_m": round(unit, 3),
                "unit_px": unit_px,
                "unit_source": source,
                "side": lat.side,
                "n_units": lat.n_units,
                "cell_m": round(lat.cell_units * unit, 3),
                "cell_units": lat.cell_units,
                "cell_source": "auto" if cell_m is None else "given",
                "n_cells": lat.n_cells,
                "padded_share": round(1 - lat.h_units * lat.w_units / lat.n_units, 3),
                **SUGGEST,
            }
            gb = lat.n_units * PIXEL_STATS * src.count * 4 / 1e9  # the pixel encoder's file
            suggest["feature_gb"] = round(gb, 4)
            if gb > FEATURE_GB_WARN:
                suggest["warning"] = (
                    f"the pixel encoder would write {gb:.1f} GB of features for {src.count} "
                    "planes at this unit; propose a coarser unit_m"
                )
        except ValueError as exc:
            suggest = {"error": str(exc), "unit_px": unit_px, **SUGGEST}
        times, names, _ = resolve_layout(src, None, None)
        stack_info = {"times": times, "bands": names, "n_times": len(times)} if times else None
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
