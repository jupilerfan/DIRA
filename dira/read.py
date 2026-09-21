# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The one `read` MCP tool over a case's `dira.dataset.Dataset`s, and the panel renderer.

One API for every case: `type` names the dataset (the case's imagery first, then any extra such
as a basemap), `bands` or an `expression` choose what to read, `buffer` turns the answer from
numbers at the location into an image around it, `period` and `stat` select and collapse time
steps. The location is fixed to the unit, so it is stated in the description and is not an
argument. Parameters no dataset of the case can serve (one dataset, no time axis) are left out
of the tool's signature. With a `view` (`dira.spatial.Explorer.view`), `path` adds a second mode:
a quadtree view of the whole region beside the map, for the holder of a goal task. Datasets
return arrays through `window`; this module validates, renders, formats and writes the
description. Building the tool does no I/O.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Sequence

import numpy as np

from dira import chips, render
from dira import expr as ex
from dira.dataset import IO_LOCK, Dataset

OUT_PX = 448
TOOL_NAMES = ("read",)
BUFFER_UNITS = 100  # the largest buffer, in units: a safety bound on the read, not a menu
MAX_IMAGES = 4  # per call


def max_buffer(ds: Dataset) -> float:
    return BUFFER_UNITS * float(ds.unit_m)


def describe(datasets: Sequence[Dataset], unit: int | None = None, view_doc: str = "") -> str:
    """The tool description the agent reads, generated from the datasets' declarations;
    `view_doc` describes the `path` mode when the tool has one."""
    ds, *others = datasets
    names = list(ds.bands)
    rgb = ", ".join(f'"{x}"' for x in (ds.true_color or names[:3]))
    box = f"{ds.unit_m:g} m square"
    per = " per time step" if ds.times else ""
    when = " at the clearest time step" if ds.times else ""
    lines = [ds.description.strip()]
    if others:
        alt = "; ".join(
            f'"{d.name}": {d.description.strip()} Bands: {", ".join(d.bands)}' for d in others
        )
        lines.append(f'type: "{ds.name}" (default) or {alt}.')
    ll = ds.lonlat(int(unit)) if unit is not None else None
    if ll is not None:
        lines.append(
            f"location: fixed at {ll[1]:.5f}, {ll[0]:.5f} (latitude, longitude); every call "
            "reads there."
        )
    elif unit is None:
        lines.append(
            "location: the unit of the task you claim with `claim_task` (its line gives the "
            "coordinates); every call reads there."
        )
    lines.append("Bands: " + "; ".join(f"{k} {v}" for k, v in ds.bands.items()) + ".")
    if ds.times:
        n = len(ds.times)
        lines.append(f"Time steps 1..{n}: step 1 is {ds.times[0]}, step {n} is {ds.times[-1]}.")
    lines += [
        f"With no arguments: a table of every band, the mean over the {box}{per} with n_px, "
        'the count of valid pixels ("-" is cloud or no data'
        + ("; black in an image is ground without imagery)." if ds.valid is not None else ")."),
        f'bands: band names, e.g. ["{names[0]}"] or [{rgb}]; one gives one table column or a '
        "grayscale image, three give an RGB image. Omit for every band (table) or true color "
        "(image).",
        f"buffer: meters from the location to the image edge, up to {max_buffer(ds):g}; returns "
        f"an image{when} instead of the table, the {box} to label outlined in red at the center.",
    ]
    if ds.times:
        lines.append(
            f"period: time steps, e.g. [8] or [6, 8, 12]; up to {MAX_IMAGES} steps come back "
            "side by side in one image, so ask for every step you want to compare in one call. "
            "Omit for all steps (table) or the clearest step (image)."
        )
    lines.append(
        "expression: one formula over band names with + - * / ** ( ) and abs sqrt log exp, "
        "instead of bands: one table column or a grayscale image."
    )
    if ds.times:
        lines.append(
            "stat: collapse the table over the period to one number per band or expression: "
            f"{', '.join(ex.STATS)} (peak and trough give the step of the max and min)."
        )
    if view_doc:
        lines.append(view_doc)
    return "\n".join(lines)


def reader(ds: Dataset, unit: int, side_map: Callable | None = None) -> Callable:
    unit = int(unit)
    box_m = float(ds.unit_m)
    n_t = len(ds.times) if ds.times else 1

    @functools.lru_cache(maxsize=4)
    def window(width_m: float, rows: tuple[int, ...]) -> np.ndarray:
        with IO_LOCK:  # GDAL handles are not thread-safe; tool calls run on threads
            arr = np.asarray(ds.window(unit, width_m, list(rows)), dtype=np.float32)
        want = (len(rows), len(ds.bands))
        if arr.ndim != 4 or arr.shape[:2] != want:
            raise ValueError(f"window returned shape {arr.shape}, expected {want} + (H, W)")
        return arr

    def width(buffer) -> float:
        b = float(buffer)
        if not 0 < b <= max_buffer(ds):
            raise ValueError(f"buffer must be between 0 and {max_buffer(ds):g} m")
        return 2.0 * b

    def table(exprs: tuple[str, ...], rows: list[int], stat: str | None) -> str:
        arr = window(box_m, tuple(rows))
        means = ex.nan_reduce(np.nanmean, arr, axis=(2, 3))
        series = {name: means[:, i] for i, name in enumerate(ds.bands)}
        values = {e: ex.evaluate(e, series) for e in exprs}
        if stat is not None:
            span = f"{rows[0] + 1}..{rows[-1] + 1}" if len(rows) > 1 else str(rows[0] + 1)
            out = []
            for name, v in values.items():
                val = ex.collapse(v, stat)
                if stat in ("peak", "trough") and np.isfinite(val):
                    val = rows[int(val) - 1] + 1  # the absolute time step, not the row
                k = int(np.isfinite(v).sum())
                out.append(
                    f"{stat} of {name} over time steps {span} = "
                    f"{ex.fmt_value(name, val, stat)} ({k} valid)"
                )
            return "\n".join(out)
        extra: dict[str, Sequence] = {"n_px": np.isfinite(arr[:, 0]).sum(axis=(1, 2)).tolist()}
        steps = None
        if ds.times:
            steps = [(t + 1, ds.times[t]) for t in rows]
            for k, v in (ds.quality(unit) or {}).items():
                extra[k] = [v[t] for t in rows]
        return ex.series_table(values, steps, ex.fmt_value, extra)

    def images(exprs: tuple[str, ...], rows: list[int], w: float) -> list:
        from mcp.server.mcpserver import Image  # the server's only mcp import; `dira` stays light

        tiles = tiles_of(ds, window(w, tuple(rows)), rows, exprs)
        box = f"the {box_m:g} m square to label is outlined in red"
        cap = f"{ds.name}, {w:g} m across, {how(ds, exprs)}; {box}."
        if len(tiles) > 1:
            steps = ", ".join(lab for lab, _ in tiles)
            cap = f"{cap} One image, steps left to right, top to bottom: {steps}."
        elif ds.times:
            cap = f"{tiles[0][0]}, {cap}"
            tiles = [("", tiles[0][1])]
        beside = side_map(unit, w) if side_map is not None and len(tiles) == 1 else None
        if beside is not None:
            cls, classes, pal = beside
            left = chips.chip(tiles[0][1], OUT_PX, box_m / w)
            right = chips.chip(render.colorize(cls, pal), OUT_PX, box_m / w)
            img = render.panel(np.asarray(left), np.asarray(right), classes, pal)
            cap = f"{cap} The current map of the same window is on the right, with its legend."
            return [cap, Image(data=chips.png(img), format="png")]
        return [cap, Image(data=chips.sheet(tiles, OUT_PX, box_m / w), format="png")]

    def read(bands, buffer, period, expression, stat) -> str | list:
        stat = (stat or "").strip() or None
        if buffer is None:
            what = exprs_of(bands, expression) or tuple(ds.bands)
            return table(what, rows_of(ds, period) or list(range(n_t)), stat)
        if stat:
            raise ValueError("stat collapses a table; omit buffer")
        exprs, rows = image_args(ds, unit, bands, expression, period)
        return images(exprs, rows, width(buffer))

    return read


def image_args(
    ds: Dataset, unit: int, bands, expression, period
) -> tuple[tuple[str, ...], list[int]]:
    """The expressions and time rows of an image read, defaults filled in and bounds checked;
    shared by `read` with a buffer and the region views."""
    exprs = exprs_of(bands, expression) or default_exprs(ds)
    if len(exprs) not in (1, 3):
        raise ValueError("bands must be one name (grayscale) or three (RGB)")
    rows = rows_of(ds, period)
    rows = rows if rows is not None else default_rows(ds, unit)
    if len(rows) > MAX_IMAGES:
        raise ValueError(f"at most {MAX_IMAGES} images per call")
    return exprs, rows


def exprs_of(bands, expression) -> tuple[str, ...] | None:
    if bands and expression:
        raise ValueError("give bands or expression, not both")
    if expression:
        return (str(expression).strip(),)
    if bands:
        return tuple(str(x).strip() for x in bands)
    return None


def rows_of(ds: Dataset, period) -> list[int] | None:
    if period is None:
        return None
    if not ds.times:
        raise ValueError(f"{ds.name} has no time axis; omit period")
    n_t = len(ds.times)
    rows = sorted({int(t) for t in period})
    if not rows or rows[0] < 1 or rows[-1] > n_t:
        raise ValueError(f"period must hold time steps 1..{n_t}")
    return [t - 1 for t in rows]


def default_rows(ds: Dataset, unit: int) -> list[int]:
    return list(ds.default_times(unit)) if ds.times else [0]


def default_exprs(ds: Dataset) -> tuple[str, ...]:
    return tuple(ds.true_color or (next(iter(ds.bands)),))


def how(ds: Dataset, exprs: Sequence[str], stretch: bool = True) -> str:
    if tuple(exprs) == tuple(ds.true_color or ()):
        return "true color"
    tail = ", 2..98 percentile stretch" if stretch else ""
    return f"RGB = {', '.join(exprs)}{tail}" if len(exprs) == 3 else f"grayscale = {exprs[0]}{tail}"


def tiles_of(
    ds: Dataset, arr: np.ndarray, rows: Sequence[int], exprs: Sequence[str]
) -> list[tuple[str, np.ndarray]]:
    fixed = tuple(exprs) == tuple(ds.true_color or ())
    lo, hi = ds.stretch
    tiles = []
    for k, t in enumerate(rows):
        bands = {name: arr[k, i] for i, name in enumerate(ds.bands)}
        planes = np.stack([ex.evaluate(e, bands) for e in exprs])
        lab = f"Step {t + 1} ({ds.times[t]})" if ds.times else ""
        tiles.append((lab, chips.to_rgb(planes, fixed=fixed, lo=lo, hi=hi)))
    return tiles


def tools(
    datasets: Sequence[Dataset], unit: int | None = None, explorer=None
) -> dict[str, Callable]:
    """The `read` tool over a case's datasets (`Case.datasets`, imagery first), bound to `unit`
    now or later through `read.bind(unit)` (a claim). An `explorer` (`dira.spatial.Explorer`)
    adds the goal holder's extras: `beside(unit, width_m)` may return `(class grid, classes,
    palette)` so the image shows the map beside the imagery (single-step images only), and
    `view(path, bands, expression, period)` serves the `path` mode that `doc()` describes.
    Without one the tool has no `path`."""
    ds = datasets[0]
    readers: dict[str, Callable] = {}
    beside = explorer.beside if explorer is not None else None

    def bind(u: int) -> None:
        readers.clear()
        readers.update({d.name: reader(d, int(u), beside if d is ds else None) for d in datasets})

    if unit is not None:
        bind(unit)

    def read(
        type: str | None = None,
        path: str | None = None,
        bands: list[str] | None = None,
        buffer: float | None = None,
        period: list[int] | None = None,
        expression: str | None = None,
        stat: str | None = None,
    ) -> str | list:
        if path is not None and explorer is not None:
            return explorer.view(path, bands, expression, period)
        if not readers:
            raise ValueError("no location yet: claim a task with `claim_task` first")
        name = type or ds.name
        if name not in readers:
            raise ValueError(f"type must be one of {list(readers)}")
        return readers[name](bands, buffer, period, expression, stat)

    read.__doc__ = describe(datasets, unit, explorer.doc() if explorer is not None else "")
    read.bind = bind  # type: ignore
    drop = set()
    if len(datasets) == 1:
        drop.add("type")
    if explorer is None:
        drop.add("path")
    if not ds.times:
        drop |= {"period", "stat"}
    sig = inspect.signature(read)  # the MCP schema is built from __signature__
    read.__signature__ = sig.replace(  # type: ignore
        parameters=[p for n, p in sig.parameters.items() if n not in drop]
    )
    return {"read": read}
