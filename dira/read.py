# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The one `read` MCP tool over a pipeline's `dira.dataset.Dataset`s, and the panel renderer.

One API for every pipeline: `dataset` names the dataset (the pipeline's imagery first, then any
extra such as a basemap), `bands` or an `expression` choose what to read, `buffer` turns the answer
from numbers at the location into an image around it, `period` and `stat` select and collapse time
steps. The location is fixed to the unit, so it is stated in the description; `lon` and `lat`
read the same way at another WGS84 point instead. Parameters no dataset of the pipeline can
serve (one dataset, no time axis), or that the run's `[ablation]` withholds (`zoom`: one fixed
image instead of `buffer`; `bands`: true color only; `timeseries`: the clearest step only; `at`:
the site only, no `lon` and `lat`), are left out of the tool's signature and its description.
With a `view` (`dira.spatial.Explorer.view`), `path` adds a second mode: a quadtree view of the
whole region beside the map, for the holder of an explore task. Datasets return arrays through
`Dataset.read` at a WGS84 point (a unit's center for the site), only the bands a formula names;
this module evaluates formulas, validates, renders,
formats and writes the description. Building the tool does no I/O. `patch` renders the one image
a labeler without tools receives.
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
MAX_IMAGES = 4  # time steps in the one image a labeler without tools receives
CLEAR_PX = 32  # pixels per side of the read that finds a square's clearest time step


def max_buffer(ds: Dataset) -> float:
    return BUFFER_UNITS * float(ds.unit_m)


def describe(
    datasets: Sequence[Dataset],
    unit: int | None = None,
    view_doc: str = "",
    *,
    zoom: bool = True,
    bands: bool = True,
    timeseries: bool = True,
    at: bool = True,
    patch_m: float | None = None,
) -> str:
    """The tool description the agent reads, generated from the datasets' declarations;
    `view_doc` describes the `path` mode when the tool has one. With `zoom` off the only image
    is `patch_m` wide (`image: true`); with `bands` off there is no band choice; with
    `timeseries` off a stack reads at its clearest step only; with `at` off every call reads at
    the site."""
    ds, *others = datasets
    names = list(ds.bands)
    rgb_names = list(ds.true_color or names[:3])
    rgb = ", ".join(f'"{x}"' for x in rgb_names)
    box = f"{ds.unit_m:g} m square"
    series = bool(ds.times) and timeseries
    per = " per time step" if series else ""
    when = " at the clearest time step" if ds.times and not timeseries else ""
    lines = [ds.description.strip()]
    if others:
        alt = "; ".join(
            f'"{d.name}": {d.description.strip()} Bands: {", ".join(d.bands)}' for d in others
        )
        lines.append(f'dataset: "{ds.name}" (default) or {alt}.')
    ll = ds.lonlat(int(unit)) if unit is not None else None
    if ll is not None:
        lines.append(
            f"location: fixed at lon {ll[0]:.5f}, lat {ll[1]:.5f}; every call "
            + ("without `lon` and `lat` " if at else "")
            + "reads there."
        )
    elif unit is None:
        lines.append(
            "location: the unit of the task you claim with `claim_task` (its line gives the "
            "coordinates); every call "
            + ("without `lon` and `lat` " if at else "")
            + "reads there."
        )
    if bands:
        lines.append("Bands: " + "; ".join(f"{k} {v}" for k, v in ds.bands.items()) + ".")
    else:
        shown = "; ".join(f"{k} {ds.bands[k]}" for k in rgb_names if k in ds.bands)
        lines.append(f"Bands: {shown}; true color only.")
    if series:
        n = len(ds.times)
        lines.append(f"Time steps 1..{n}: step 1 is {ds.times[0]}, step {n} is {ds.times[-1]}.")
    what = "every band" if bands else "the true-color bands"
    table_when = "" if series else when
    lines.append(
        f"With no arguments: a table of {what}, the mean over the {box}{per}{table_when} with "
        'n_px, the count of valid pixels ("-" is cloud or no data'
        + ("; black in an image is ground without imagery)." if ds.valid is not None else ").")
    )
    if bands:
        lines.append(
            f'bands: band names, e.g. ["{names[0]}"] or [{rgb}]; one gives one table column or '
            "a grayscale image, three give an RGB image. Omit for every band (table) or true "
            "color (image)."
        )
    if zoom:
        lines.append(
            f"buffer: meters from the location to the image edge, up to {max_buffer(ds):g}; "
            f"returns an image{when} instead of the table, the {box} to label outlined in red at "
            "the center."
        )
    else:
        lines.append(
            f"image: true returns the {patch_m:g} m wide image around the location{when} instead "
            f"of the table, the {box} to label outlined in red at the center."
        )
    if series:
        lines.append(
            "period: time steps, e.g. [8] or [6, 8, 12]; an image shows the steps side by side, "
            "so ask for every step you want to compare in one call. Omit for every step."
        )
    if bands:
        lines.append(
            "expression: one formula over band names with + - * / ** ( ) and abs sqrt log exp, "
            "instead of bands: one table column or a grayscale image."
        )
    if series:
        lines.append(
            "stat: collapse the table over the period to one number per band or expression: "
            f"{', '.join(ex.STATS)} (peak and trough give the step of the max and min)."
        )
    if at:
        lines.append(
            "lon, lat: a WGS84 point to read instead, the same way, e.g. to compare with a place "
            "whose class you are sure of; any dataset whose imagery covers it. Give both."
        )
    if view_doc:
        lines.append(view_doc)
    return "\n".join(lines)


def reader(
    ds: Dataset,
    ll: tuple[float, float],
    side_map: Callable | None = None,
    *,
    site: bool = True,
    zoom: bool = True,
    bands: bool = True,
    timeseries: bool = True,
    patch_m: float | None = None,
) -> Callable:
    """The read of one dataset at one WGS84 point `ll` (lon, lat): the labeler's site, or with
    `site` off a point named by `at`, which must have data. `side_map(width_m)` may return the
    map beside a single-step image. The keyword flags are the `[ablation]` switches: with `zoom`
    off `image=True` reads the one `patch_m`-wide image and `buffer` is ignored; with `bands` off
    every read is true color; with `timeseries` off every read is the clearest step."""
    box_m = float(ds.unit_m)
    use_zoom, use_bands, use_series = zoom, bands, timeseries

    @functools.lru_cache(maxsize=4)
    def pixels(width_m: float, rows: tuple[int, ...], names: tuple[str, ...]) -> np.ndarray:
        with IO_LOCK:  # GDAL handles are not thread-safe; tool calls run on threads
            arr = np.asarray(ds.read(*ll, width_m, list(names), list(rows)), dtype=np.float32)
        want = (len(rows), len(names))
        if arr.ndim != 4 or arr.shape[:2] != want:
            raise ValueError(f"read returned shape {arr.shape}, expected {want} + (H, W)")
        if not site and not np.isfinite(arr).any():
            raise ValueError(f"no {ds.name} data at lon {ll[0]:.5f}, lat {ll[1]:.5f}")
        return arr

    @functools.cache
    def clearest() -> int:  # with `timeseries` off: the one step every read here shows
        return clearest_row(ds, ll, 2 * patch_m if patch_m else 16 * box_m)

    def width(buffer) -> float:
        b = float(buffer)
        if not 0 < b <= max_buffer(ds):
            raise ValueError(f"buffer must be between 0 and {max_buffer(ds):g} m")
        return 2.0 * b

    def table(exprs: tuple[str, ...], rows: list[int], stat: str | None) -> str:
        names = names_in(ds, exprs)
        arr = pixels(box_m, tuple(rows), names)
        means = ex.nan_reduce(np.nanmean, arr, axis=(2, 3))
        series = {name: means[:, i] for i, name in enumerate(names)}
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
        steps = [(t + 1, ds.times[t]) for t in rows] if ds.times else None
        return ex.series_table(values, steps, ex.fmt_value, extra)

    def images(exprs: tuple[str, ...], rows: list[int], w: float) -> list:
        from mcp.server.mcpserver import Image  # the server's only mcp import; `dira` stays light

        names = names_in(ds, exprs)
        tiles = tiles_of(ds, pixels(w, tuple(rows), names), rows, exprs, names)
        what = "to label" if site else f"at lon {ll[0]:.5f}, lat {ll[1]:.5f}"
        box = f"the {box_m:g} m square {what} is outlined in red"
        cap = f"{ds.name}, {w:g} m across, {how(ds, exprs)}; {box}."
        if len(tiles) > 1:
            steps = ", ".join(lab for lab, _ in tiles)
            cap = f"{cap} One image, steps left to right, top to bottom: {steps}."
        elif ds.times:
            cap = f"{tiles[0][0]}, {cap}"
            tiles = [("", tiles[0][1])]
        beside = side_map(w) if side_map is not None and len(tiles) == 1 else None
        if beside is not None:
            cls, classes, pal = beside
            left = chips.chip(tiles[0][1], OUT_PX, box_m / w)
            right = chips.chip(render.colorize(cls, pal), OUT_PX, box_m / w)
            img = render.panel(np.asarray(left), np.asarray(right), classes, pal)
            cap = f"{cap} The current map of the same window is on the right, with its legend."
            return [cap, Image(data=chips.png(img), format="png")]
        return [cap, Image(data=chips.sheet(tiles, OUT_PX, box_m / w), format="png")]

    def read(bands, buffer, period, expression, stat, image=None) -> str | list:
        if not use_zoom:
            buffer = patch_m if image else None
        if not use_bands:
            bands, expression = (list(ds.true_color) if ds.true_color else None), None
        if not use_series:
            period = [clearest() + 1] if ds.times else None
            stat = None
        stat = (stat or "").strip() or None
        if buffer is None:
            what = exprs_of(bands, expression) or tuple(ds.bands)
            return table(what, rows_of(ds, period) or all_rows(ds), stat)
        if stat:
            raise ValueError("stat collapses a table; omit buffer")
        exprs, rows = image_args(ds, bands, expression, period)
        return images(exprs, rows, width(buffer))

    return read


def point(lon, lat) -> tuple[float, float]:
    """(lon, lat) as floats; or a ValueError naming the form."""
    if lon is None or lat is None:
        raise ValueError("give both lon and lat")
    try:
        x, y = float(lon), float(lat)
    except (TypeError, ValueError):
        raise ValueError("lon and lat must be numbers") from None
    if not (-180 <= x <= 180 and -90 <= y <= 90):
        raise ValueError(f"lon {x}, lat {y} is not a WGS84 point")
    return x, y


def image_args(ds: Dataset, bands, expression, period) -> tuple[tuple[str, ...], list[int]]:
    """The expressions and time rows of an image read, defaults filled in and bounds checked;
    shared by `read` with a buffer and the region views. Without `period`, every time step."""
    exprs = exprs_of(bands, expression) or default_exprs(ds)
    if len(exprs) not in (1, 3):
        raise ValueError("bands must be one name (grayscale) or three (RGB)")
    rows = rows_of(ds, period)
    return exprs, rows if rows is not None else all_rows(ds)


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


def all_rows(ds: Dataset) -> list[int]:
    return list(range(len(ds.times))) if ds.times else [0]


def clearest_row(ds: Dataset, ll: tuple[float, float], width_m: float) -> int:
    """The time step with the most data in the square `width_m` wide around the WGS84 point
    (lon, lat), the latest among ties: the one step a single image shows. 0 for static data."""
    if not ds.times:
        return 0
    with IO_LOCK:
        arr = np.asarray(ds.read(*ll, width_m, [next(iter(ds.bands))], None, CLEAR_PX))
    n = np.isfinite(arr).sum(axis=(1, 2, 3))
    return int(np.flatnonzero(n == n.max())[-1])


def names_in(ds: Dataset, exprs: Sequence[str]) -> tuple[str, ...]:
    """The bands `exprs` use, in `ds.bands` order; the first band when they name none."""
    used: set[str] = set()
    for e in exprs:
        used |= ex.names(e)
    unknown = sorted(used - set(ds.bands))
    if unknown:
        raise ValueError(f"unknown name {unknown[0]!r}; bands are {', '.join(ds.bands)}")
    names = tuple(b for b in ds.bands if b in used)
    return names or (next(iter(ds.bands)),)


def default_exprs(ds: Dataset) -> tuple[str, ...]:
    return tuple(ds.true_color or (next(iter(ds.bands)),))


def how(ds: Dataset, exprs: Sequence[str], stretch: bool = True) -> str:
    if tuple(exprs) == tuple(ds.true_color or ()):
        return "true color"
    tail = ", 2..98 percentile stretch" if stretch else ""
    return f"RGB = {', '.join(exprs)}{tail}" if len(exprs) == 3 else f"grayscale = {exprs[0]}{tail}"


def tiles_of(
    ds: Dataset,
    arr: np.ndarray,
    rows: Sequence[int],
    exprs: Sequence[str],
    names: Sequence[str],
) -> list[tuple[str, np.ndarray]]:
    """One RGB tile per time step of `arr`, whose bands are `names`."""
    fixed = ds.stretch if tuple(exprs) == tuple(ds.true_color or ()) else None
    tiles = []
    for k, t in enumerate(rows):
        bands = {name: arr[k, i] for i, name in enumerate(names)}
        planes = np.stack([ex.evaluate(e, bands) for e in exprs])
        lab = f"Step {t + 1} ({ds.times[t]})" if ds.times else ""
        tiles.append((lab, chips.to_rgb(planes, fixed)))
    return tiles


def patch_rows(ds: Dataset, ll: tuple[float, float], width_m: float) -> list[int]:
    """The time steps a labeler without tools sees: for a stack, `MAX_IMAGES` steps spread evenly
    over the series, the clearest step among them; one step for a static image."""
    if not ds.times or len(ds.times) <= MAX_IMAGES:
        return all_rows(ds)
    n = len(ds.times)
    picks = [int(round(x)) for x in np.linspace(0, n - 1, MAX_IMAGES)]
    view = clearest_row(ds, ll, width_m)
    if view not in picks:
        picks[int(np.argmin([abs(p - view) for p in picks]))] = view
    return sorted(set(picks))


def patch(ds: Dataset, unit: int, buffer_m: float) -> tuple[str, bytes]:
    """The one image a labeler without tools receives: true color, `2 * buffer_m` across, the
    unit outlined in red; for a stack, `patch_rows` steps side by side in one sheet. The caption
    and the PNG."""
    ll = ds.center(unit)
    w = 2.0 * float(buffer_m)
    exprs = default_exprs(ds)
    rows = patch_rows(ds, ll, w)
    names = names_in(ds, exprs)
    with IO_LOCK:
        arr = np.asarray(ds.read(*ll, w, list(names), rows), dtype=np.float32)
    tiles = tiles_of(ds, arr, rows, exprs, names)
    cap = (
        f"{ds.name}, {w:g} m across, {how(ds, exprs)}; the {ds.unit_m:g} m square to label is "
        "outlined in red."
    )
    if len(tiles) > 1:
        steps = ", ".join(lab for lab, _ in tiles)
        cap = f"{cap} One image, steps left to right, top to bottom: {steps}."
    elif ds.times:
        cap = f"{tiles[0][0]}, {cap}"
        tiles = [("", tiles[0][1])]
    return cap, chips.sheet(tiles, OUT_PX, float(ds.unit_m) / w)


def tools(
    datasets: Sequence[Dataset],
    unit: int | None = None,
    explorer=None,
    *,
    zoom: bool = True,
    bands: bool = True,
    timeseries: bool = True,
    at: bool = True,
    patch_units: int = 8,
) -> dict[str, Callable]:
    """The `read` tool over a pipeline's datasets (`Pipeline.datasets`, imagery first), bound to
    `unit` now or later through `read.bind(unit)` (a claim). An `explorer` (`dira.spatial.Explorer`)
    adds the explore holder's extras: `beside(unit, width_m)` may return `(class grid, classes,
    palette)` so the image shows the map beside the imagery (single-step images only), and
    `view(path, bands, expression, period)` serves the `path` mode that `doc()` describes.
    Without one the tool has no `path`. `lon` and `lat` read any dataset at another WGS84 point,
    before a claim too. The keyword flags are the `[ablation]` switches: a parameter they
    withhold leaves the signature, so the schema the model sees has no trace of it;
    `patch_units` is the half-width, in units, of the one image `zoom` off allows."""
    ds = datasets[0]
    by_name = {d.name: d for d in datasets}
    use_zoom, use_bands, use_series, use_at = zoom, bands, timeseries, at
    patch_m = float(patch_units) * float(ds.unit_m)
    readers: dict[str, Callable] = {}
    beside = explorer.beside if explorer is not None else None

    make = functools.partial(
        reader, zoom=use_zoom, bands=use_bands, timeseries=use_series, patch_m=patch_m
    )

    @functools.lru_cache(maxsize=4)  # each reader keeps up to four arrays
    def away(name: str, ll: tuple[float, float]) -> Callable:
        return make(by_name[name], ll, site=False)

    def bind(u: int) -> None:
        readers.clear()
        ll = ds.center(u)
        for d in datasets:
            side = functools.partial(beside, int(u)) if d is ds and beside is not None else None
            readers[d.name] = make(d, ll, side)

    if unit is not None:
        bind(unit)

    def read(
        dataset: str | None = None,
        path: str | None = None,
        bands: list[str] | None = None,
        buffer: float | None = None,
        image: bool | None = None,
        period: list[int] | None = None,
        expression: str | None = None,
        stat: str | None = None,
        lon: float | None = None,
        lat: float | None = None,
    ) -> str | list:
        if not use_bands:
            bands, expression = None, None
        if not use_series:
            period = None
        if not use_at:
            lon, lat = None, None
        elsewhere = lon is not None or lat is not None
        if elsewhere and path is not None:
            raise ValueError("give path or lon and lat, not both")
        if path is not None and explorer is not None:
            return explorer.view(path, bands, expression, period)
        name = dataset or ds.name
        if name not in by_name:
            raise ValueError(f"dataset must be one of {list(by_name)}")
        if elsewhere:
            return away(name, point(lon, lat))(bands, buffer, period, expression, stat, image)
        if not readers:
            raise ValueError("no location yet: claim a task with `claim_task` first")
        return readers[name](bands, buffer, period, expression, stat, image)

    view_doc = ""
    if explorer is not None:
        view_doc = explorer.doc(zoom=use_zoom, bands=use_bands, timeseries=use_series)
    read.__doc__ = describe(
        datasets,
        unit,
        view_doc,
        zoom=use_zoom,
        bands=use_bands,
        timeseries=use_series,
        at=use_at,
        patch_m=2 * patch_m,
    )
    read.bind = bind  # type: ignore
    drop = {"image" if use_zoom else "buffer"}
    if len(datasets) == 1:
        drop.add("dataset")
    if explorer is None:
        drop.add("path")
    if not ds.times or not use_series:
        drop |= {"period", "stat"}
    if not use_bands:
        drop |= {"bands", "expression"}
    if not use_at:
        drop |= {"lon", "lat"}
    sig = inspect.signature(read)  # the MCP schema is built from __signature__
    read.__signature__ = sig.replace(  # type: ignore
        parameters=[p for n, p in sig.parameters.items() if n not in drop]
    )
    return {"read": read}
