# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import MaskFlags, Resampling
from rasterio.transform import from_bounds
from rasterio.windows import Window

from dira.core import part_path
from dira.dataset import IO_LOCK, Dataset, select, span
from dira.facts import res_m
from dira.layout import Box, Layout

COG = {
    "driver": "COG",
    "BLOCKSIZE": 256,
    "NUM_THREADS": "ALL_CPUS",
    "BIGTIFF": "IF_SAFER",
    "OVERVIEW_RESAMPLING": "AVERAGE",
    "COMPRESS": "ZSTD",
    "LEVEL": 9,
    "PREDICTOR": 2,
}
MAP_PX_MIN, MAP_PX_MAX = 1, 64
ROWS_PER_WRITE = 1024
PIXEL_STATS = 3
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dira" / "cog"


def is_tiled(src) -> bool:
    return bool(src.profile.get("tiled")) or src.block_shapes[0][1] < src.width


def needs_prepare(src) -> bool:
    return not is_tiled(src) or not src.overviews(1)


def _write_cog(src, out: Path) -> None:
    tmp = part_path(out)
    band_masks = any(not flags for flags in src.mask_flag_enums)
    profile = COG | {
        "crs": src.crs,
        "transform": src.transform,
        "width": src.width,
        "height": src.height,
        "count": src.count,
        "dtype": src.dtypes[0],
        "nodata": src.nodata,
        "OVERVIEWS": "IGNORE_EXISTING",
    }
    if band_masks and profile["nodata"] is None:
        profile["dtype"] = np.result_type(np.dtype(src.dtypes[0]), np.float32).name
        profile["nodata"] = np.nan
    with rasterio.open(tmp, "w", **profile) as dst:
        for r0 in range(0, src.height, ROWS_PER_WRITE):
            r1 = min(r0 + ROWS_PER_WRITE, src.height)
            for c0 in range(0, src.width, ROWS_PER_WRITE):
                c1 = min(c0 + ROWS_PER_WRITE, src.width)
                win = Window.from_slices((r0, r1), (c0, c1))
                for index in src.indexes:
                    raw = src.read(index, window=win, masked=band_masks)
                    if band_masks:
                        raw = raw.astype(profile["dtype"]).filled(profile["nodata"])
                    dst.write(raw, index, window=win)
                if not band_masks and any(
                    MaskFlags.per_dataset in flags for flags in src.mask_flag_enums
                ):
                    dst.write_mask(src.dataset_mask(window=win), window=win)
        for i, d in enumerate(src.descriptions):
            if d:
                dst.set_band_description(i + 1, d)
        dst.update_tags(**user_tags(src))
    os.replace(tmp, out)


def source_id(image: Path) -> str:
    st = image.stat()
    key = f"{image.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:12]


def prepare(image: Path, cache_dir: Path | None = None) -> Path:
    image = Path(image)
    with rasterio.open(image) as src:
        if src.crs is None:
            raise ValueError(f"{image}: raster has no CRS; assign its source CRS before reading")
        band_masks = any(not flags for flags in src.mask_flag_enums)
        if not needs_prepare(src) and not band_masks:
            return image
        policy = "native"
        if band_masks:
            policy += "-band-masks"
        out = Path(cache_dir or DEFAULT_CACHE) / f"{image.stem}-{source_id(image)}-{policy}.tif"
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_cog(src, out)
    return out


def map_px_for(res: float, pixel_m: float | None) -> int:
    if pixel_m is None:
        return 1
    return int(min(MAP_PX_MAX, max(MAP_PX_MIN, round(float(pixel_m) / res))))


def slugs(descriptions: Sequence[str | None]) -> list[str]:
    names = []
    for i, d in enumerate(descriptions):
        n = re.sub(r"[^0-9a-zA-Z_]+", "_", str(d or "")).strip("_").lower()
        if not n or not n[0].isalpha():
            n = f"b{i + 1}"
        names.append(n)
    if len(set(names)) != len(names):
        names = [f"b{i + 1}" for i in range(len(names))]
    return names


def canonical(
    names: list[str], descs: list[str], cls: type[RasterDataset], given: bool
) -> list[str]:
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
    if isinstance(value, dict):
        vals = [float(value.get(n, default)) for n in names]
    else:
        vals = [float(value)] * len(names)
    return np.asarray(vals, dtype=np.float32)


def user_tags(src) -> dict[str, str]:
    return {k: str(v) for k, v in src.tags().items() if not str(k).startswith("TIFFTAG_")}


def stack_layout(
    descriptions: Sequence[str | None], tags: dict | None = None
) -> tuple[list[str], list[str]] | None:
    n, tags = len(descriptions), tags or {}
    try:
        time_labels, bands = names_tag(tags["time_labels"]), names_tag(tags["bands"])
    except (KeyError, TypeError):
        time_labels, bands = None, None
    ok = isinstance(time_labels, list) and isinstance(bands, list) and len(time_labels) >= 2
    if ok and len(time_labels) * len(bands) == n and len(set(map(str, bands))) == len(bands):
        return [str(t) for t in time_labels], [str(b) for b in bands]
    parts = [str(d or "").split("_") for d in descriptions]
    if n < 2 or any(not all(p) for p in parts):
        return None
    for b in range(1, n // 2 + 1):
        if n % b == 0 and (layout := _split_layout(parts, b)):
            return layout
    return None


def names_tag(value: str):
    try:
        return json.loads(value)
    except ValueError:
        return value.split(",")


def iso_time(label) -> str:
    span(str(label))
    return str(label).strip()


def _common_prefix(parts: list[list[str]]) -> int:
    k = 0
    while all(len(p) > k + 1 and p[k] == parts[0][k] for p in parts):
        k += 1
    return k


def _split_layout(parts: list[list[str]], b: int) -> tuple[list[str], list[str]] | None:
    if b == 1:
        k = _common_prefix([p[::-1] for p in parts])
        return (["_".join(p[:-k]) for p in parts], ["_".join(parts[0][-k:])]) if k else None
    time_labels, bands = [], None
    for row in range(len(parts) // b):
        block = parts[row * b : (row + 1) * b]
        k = _common_prefix(block)
        if k == 0:
            return None
        time_labels.append("_".join(block[0][:k]))
        cols = ["_".join(p[k:]) for p in block]
        if bands is None:
            bands = cols
        elif cols != bands:
            return None
    return (time_labels, bands) if bands and len(set(bands)) == b else None


def describe(
    src,
    names: list[str],
    color,
    user: str,
    time_labels: Sequence[str] | None = None,
) -> str:
    res = res_m(src)
    w, h = src.width, src.height
    where = str(src.crs)
    parts = [user.strip()] if user and user.strip() else []
    nb = len(names)
    what = f"{nb} band{'s' if nb != 1 else ''} ({', '.join(names)})"
    if time_labels:
        what += f" x {len(time_labels)} time steps ({time_labels[0]} to {time_labels[-1]})"
    parts.append(
        f"{what}, {res:g} m pixels, "
        f"{w} x {h} px ({w * res / 1000:.1f} x {h * res / 1000:.1f} km), {where}."
    )
    if len(color) == 3:
        parts.append(f"The default image is true color ({', '.join(color)}).")
    else:
        parts.append(f"The default image is grayscale ({names[0]}).")
    return " ".join(parts)


def resolve_layout(
    src, time_labels: Sequence[str] | None, bands: Sequence[str] | None
) -> tuple[list[str] | None, list[str], list[str]]:
    n = src.count
    found = stack_layout(src.descriptions, src.tags())
    if time_labels:
        time_labels = [str(t) for t in time_labels]
        if n % len(time_labels):
            raise ValueError(f"{n} planes do not split into {len(time_labels)} time steps")
        b = n // len(time_labels)
        same = found and len(found[0]) == len(time_labels)
        descs = found[1] if same else list(src.descriptions[:b])
        if len(time_labels) == 1:
            time_labels = None
    elif found:
        time_labels, descs = found
    else:
        time_labels, descs = None, list(src.descriptions)
    if bands:
        names = [str(x) for x in bands]
        if len(names) != len(descs):
            raise ValueError(f"{len(names)} band names for {len(descs)} bands")
    else:
        names = slugs(descs)
    dates = [iso_time(t) for t in time_labels] if time_labels else None
    return dates, names, [str(d or "") for d in descs]


class RasterDataset(Dataset):
    name = "image"
    all_bands: dict[str, str] | None = None
    aliases: dict[str, str] = {}
    color: tuple[str, ...] = ()
    scale: float | dict[str, float] = 1.0
    offset: float | dict[str, float] = 0.0
    nodata: float | None = None
    blurb: str = ""
    res: float

    def __init__(
        self,
        image: Path | str,
        *,
        bands: Sequence[str] | None = None,
        time_labels: Sequence[str] | None = None,
        color: Sequence[str] | None = None,
        description: str = "",
        cache_dir: Path | None = None,
        nodata: float | None = None,
    ):
        self.source = Path(image)
        self.path = prepare(self.source, cache_dir)
        self._src = None
        self._overviews: dict[int, rasterio.DatasetReader] = {}
        src = self.src
        self.crs, self.transform = src.crs, src.transform
        b = src.bounds
        self.bounds = (float(b.left), float(b.bottom), float(b.right), float(b.top))
        self.width, self.height = int(src.width), int(src.height)
        self._native_layout = Layout(self.crs, self.transform, self.height, self.width)
        self.res = res_m(src)
        names = self._layout(src, bands, time_labels, color, nodata)
        self._native_masked = any(
            flags != [MaskFlags.all_valid]
            and not (flags == [MaskFlags.nodata] and value == self.nodata)
            for flags, value in zip(src.mask_flag_enums, src.nodatavals)
        )
        self.description = describe(
            src,
            names,
            self.color,
            description or self.blurb,
            self._dates,
        )

    def _layout(self, src, bands, time_labels, color, nodata) -> list[str]:
        nodata = type(self).nodata if nodata is None else nodata
        self.nodata = src.nodata if nodata is None else nodata
        self._dates, names, descs = resolve_layout(src, time_labels, bands)
        names = canonical(names, descs, type(self), bands is not None)
        self.n_bands = len(names)
        known = self.all_bands or {}
        self.bands = {n: known.get(n) or d or n for n, d in zip(names, descs)}
        self._scale = per_band(self.scale, names, 1.0)
        self._offset = per_band(self.offset, names, 0.0)
        self._scaled = bool((self._scale != 1).any() or (self._offset != 0).any())
        if color:
            rgb = [str(b) for b in color]
        else:
            rgb = list(type(self).color or (names[:3] if self.all_bands is None else ()))
        if len(rgb) not in (1, 3) or not set(rgb) <= set(names):
            if color:
                raise ValueError(f"color must name one or three of {names}")
            self.color = ()
        else:
            self.color = tuple(rgb)
        return names

    def plane_index(self, t: int, b: int) -> int:
        return t * self.n_bands + b + 1

    def dates(self) -> list[str]:
        return list(self._dates or [])

    @property
    def src(self):
        if self._src is None or self._src.closed:
            self._src = rasterio.open(self.path)
        return self._src

    def close(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None
        for src in self._overviews.values():
            src.close()
        self._overviews.clear()

    def planes(self, arr: np.ndarray, positions: Sequence[int] | None = None) -> np.ndarray:
        out = arr.astype(np.float32)
        if self.nodata is not None and np.isfinite(self.nodata):
            out[arr == self.nodata] = np.nan
        if positions is None:
            k, rem = divmod(arr.shape[0], self.n_bands)
            if rem:
                raise ValueError(f"{arr.shape[0]} planes are not a multiple of {self.n_bands}")
            positions = list(range(self.n_bands)) * k
        if len(positions) != arr.shape[0]:
            raise ValueError("one band position is required per plane")
        if self._scaled:
            shape = (-1,) + (1,) * (arr.ndim - 1)
            out *= self._scale[list(positions)].reshape(shape)
            out += self._offset[list(positions)].reshape(shape)
        return out

    def planes_masked(
        self, arr: np.ma.MaskedArray, positions: Sequence[int] | None = None
    ) -> np.ndarray:
        out = self.planes(np.ma.getdata(arr), positions)
        out[np.ma.getmaskarray(arr)] = np.nan
        return out

    def read(
        self,
        box: Box,
        bands: Sequence[str] | None = None,
        dates: Sequence[str] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        if (width is None) != (height is None):
            raise ValueError("give both width and height")
        if width is not None and (
            not isinstance(width, (int, np.integer))
            or not isinstance(height, (int, np.integer))
            or width < 1
            or height < 1
        ):
            raise ValueError("width and height must be positive integers")
        pos = self._band_positions(bands)
        pos = list(range(self.n_bands)) if pos is None else pos
        steps = select(self._dates or [], dates)
        labels = [self._dates[t] for t in steps] if self._dates else [""]
        return self._read(box, pos, steps, width, height), labels

    def _read(self, box: Box, pos: list[int], steps: list[int], width, height) -> np.ndarray:
        with IO_LOCK:
            indexes = [self.plane_index(t, b) for t in steps for b in pos]
            positions = pos * len(steps)
            if width is not None and height is not None:
                if not indexes:
                    return np.full((len(steps), len(pos), height, width), np.nan, np.float32)
                return self._grid_read(box, width, height, indexes, positions).reshape(
                    len(steps), len(pos), height, width
                )
            windows = self._native_windows(box)
            height = max(h for _, _, h, _, _ in windows)
            width = sum(w for _, _, _, w, _ in windows)
            out = np.full((len(steps), len(pos), height, width), np.nan, np.float32)
            offset = 0
            for row0, col0, h, w, keep in windows:
                tile = out[:, :, :h, offset : offset + w]
                r0, c0 = max(row0, 0), max(col0, 0)
                r1, c1 = min(row0 + h, self.height), min(col0 + w, self.width)
                if indexes and r1 > r0 and c1 > c0:
                    win = Window.from_slices((r0, r1), (c0, c1))
                    raw = self.src.read(indexes, window=win, masked=self._native_masked)
                    values = (
                        self.planes_masked(raw, positions)
                        if self._native_masked
                        else self.planes(raw, positions)
                    )
                    tile[:, :, r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = values.reshape(
                        len(steps), len(pos), r1 - r0, c1 - c0
                    )
                if keep is not None:
                    tile[:, :, ~keep] = np.nan
                offset += w
            return out

    def _native_windows(self, box: Box):
        from dira.layout import transformer

        t = self.transform
        if box.crs == self.crs and t.b == t.d == 0 and t.a > 0 and t.e < 0:
            return [(*self._native_layout.centered_window(box.bounds), None)]
        lay = self._native_layout
        project = transformer(box.crs, self.crs)
        west, south, east, north = project.transform_bounds(*box.bounds)
        boxes = [Box(self.crs, (west, south, east, north))] if west <= east else []
        if west > east:
            boxes = [
                Box(self.crs, (left + shift, south, right + shift, north))
                for left, right in ((west, 180.0), (-180.0, east))
                for shift in (-360.0, 0.0, 360.0)
                if left < right and right + shift > self.bounds[0] and left + shift < self.bounds[2]
            ]
        windows = []
        for candidate in boxes:
            r0, c0, r1, c1 = lay.span(candidate)
            h, w = r1 - r0, c1 - c0
            if h <= 0 or w <= 0:
                continue
            rows, cols = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            keep = lay.in_region(box, (rows * self.width + cols).ravel()).reshape(h, w)
            if west > east:
                xs, _ = t * (cols + 0.5, rows + 0.5)
                keep &= (xs >= candidate.bounds[0]) & (xs < candidate.bounds[2])
            if keep.any():
                rs = np.flatnonzero(keep.any(axis=1))
                cs = np.flatnonzero(keep.any(axis=0))
                top, bottom, left, right = rs.min(), rs.max() + 1, cs.min(), cs.max() + 1
                windows.append(
                    (r0 + top, c0 + left, bottom - top, right - left, keep[top:bottom, left:right])
                )
        if windows:
            return windows
        west, south, east, north = box.bounds
        x, y = project.transform((west + east) / 2, (south + north) / 2)
        c, r = (math.floor(v + 1e-6) for v in ~t * (x, y))
        return [(r, c, 1, 1, None)]

    def _grid_read(self, box: Box, width: int, height: int, indexes, positions) -> np.ndarray:
        from rasterio.warp import reproject
        from rasterio.windows import from_bounds as window_from_bounds

        from dira.layout import transformer

        src = self.src
        t = src.transform
        if box.crs == self.crs and t.b == t.d == 0 and t.a > 0 and t.e < 0:
            win = window_from_bounds(*box.bounds, transform=t)
            if min(win.width, win.height) >= 1e-6:
                win = win.round(6)
            clipped = win.crop(src.height, src.width)
            if not clipped.width or not clipped.height:
                return np.full((len(indexes), height, width), np.nan, np.float32)
            sx, sy = width / win.width, height / win.height
            left, top = (clipped.col_off - win.col_off) * sx, (clipped.row_off - win.row_off) * sy
            edges = (left, top, left + clipped.width * sx, top + clipped.height * sy)
            if (
                all(abs(v - round(v)) < 1e-6 for v in edges)
                and round(edges[2]) > round(edges[0])
                and round(edges[3]) > round(edges[1])
            ):
                c0, r0, c1, r1 = (round(v) for v in edges)
                raw = src.read(
                    indexes,
                    window=clipped,
                    out_shape=(len(indexes), r1 - r0, c1 - c0),
                    resampling=Resampling.average,
                    masked=True,
                )
                values = self.planes_masked(raw, positions)
                if (r1 - r0, c1 - c0) == (height, width):
                    return values
                out = np.full((len(indexes), height, width), np.nan, np.float32)
                out[:, r0:r1, c0:c1] = values
                return out

        grid = from_bounds(*box.bounds, width, height)
        src_crs = self.crs
        if src_crs.is_geographic:
            src_crs = rasterio.CRS.from_dict(
                src_crs.to_dict() | {"lon_wrap": (self.bounds[0] + self.bounds[2]) / 2}
            )
        x, y = grid * (width / 2, height / 2)
        xs, ys = transformer(box.crs, src_crs).transform([x, x + grid.a, x], [y, y, y + grid.e])
        dx, dy = np.asarray(xs[1:]) - xs[0], np.asarray(ys[1:]) - ys[0]
        if src_crs.is_geographic:
            dx = (dx + 180) % 360 - 180
        inv = ~t
        scale = np.hypot(inv.a * dx + inv.b * dy, inv.d * dx + inv.e * dy).min()
        levels = [i for i, f in enumerate(src.overviews(1)) if f <= scale]
        if levels:
            level = levels[-1]
            if level not in self._overviews:
                self._overviews[level] = rasterio.open(self.path, overview_level=level)
            src = self._overviews[level]
        out = np.full((len(indexes), height, width), np.nan, np.float32)
        reproject(
            rasterio.band(src, indexes),
            out,
            src_crs=src_crs,
            dst_crs=box.crs,
            dst_transform=grid,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
            resampling=Resampling.average,
            warp_mem_limit=32,
            UNIFIED_SRC_NODATA="NO",
        )
        return self.planes(out, positions)

    def _band_positions(self, bands: Sequence[str] | None) -> list[int] | None:
        if bands is None:
            return None
        names = list(self.bands)
        unknown = [b for b in bands if b not in self.bands]
        if unknown:
            raise ValueError(f"{self.name} has no band {unknown[0]!r}; its bands are {names}")
        return [names.index(b) for b in bands]
