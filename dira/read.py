# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The one `read` MCP tool over a pipeline's `dira.dataset.Dataset`s, and the panel renderer.

One API for every pipeline: `lon` and `lat` name the place, `dataset` the dataset (the
pipeline's imagery first, then any extra such as a basemap), `bands` or an `expression` choose what
to read, `buffer` turns the answer from numbers at the place into an image around it, `period` and
`stat` select and collapse dates. Every call names its place, and the job's `Places` (its
allow list) decides whether it may read there: its site, and any other point for a dataset that
is not `site_only`. Parameters no dataset of the pipeline can serve (one dataset, no time axis)
are left out of the tool's signature and its description.
With an explorer (`dira.spatial.Explorer`), a place can also be a quadtree view: `path` alone
moves the job to that view and shows it, and `path` with `x` and `y` (percent of that view) names
a spot, converted to lon and lat and read like them. A call with no place fails. Datasets return
arrays through `Dataset.read` at a WGS84 point, only the bands a formula names, and every image
at OUT_PX pixels a side however wide, so a wide view costs no more than a narrow one; this
module evaluates formulas, validates, renders, formats and writes the description. Building the
tool does no I/O.
"""

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable, Sequence

import numpy as np

from dira import chips
from dira import expr as ex
from dira.dataset import IO_LOCK, Dataset, span

OUT_PX = 448
TOOL_NAMES = ("read",)
CLEAR_PX = 32  # pixels per side of the read that finds a square's clearest date


def near(a: tuple[float, float], b: tuple[float, float], m: float) -> bool:
    """Two WGS84 points at most `m` meters apart (equirectangular, for distances of a few units)."""
    dx = (a[0] - b[0]) * 111_320.0 * math.cos(math.radians((a[1] + b[1]) / 2))
    dy = (a[1] - b[1]) * 110_540.0
    return math.hypot(dx, dy) <= m


class Places:
    """Where one job's `read` may go, its allow list. The site (the held task's place, set at
    the job's start or by a pin) takes every dataset; any other point takes every dataset that is
    not `site_only`. A point within one `unit_m` (the labeled square) of the site reads the site."""

    def __init__(self, unit_m: float):
        self.unit_m = float(unit_m)
        self.center: tuple[float, float] | None = None  # the site's WGS84 point

    def site(self, lon: float, lat: float) -> None:
        self.center = (float(lon), float(lat))

    def resolve(self, d: Dataset, ll: tuple[float, float]) -> tuple[tuple[float, float], str]:
        """The point to read and what it is: "site" or "away"; a ValueError naming the places
        this job may read when the list refuses it."""
        if self.center is not None and near(ll, self.center, self.unit_m):
            return self.center, "site"
        if not d.site_only:
            return ll, "away"
        raise ValueError(self.where(d))

    def where(self, d: Dataset) -> str:
        if self.center is None:
            return "no site yet: read views with a path, then `pin` your site"
        lon, lat = self.center
        return f"read {d.name} at your site, lon {lon:.5f}, lat {lat:.5f}"


def describe(
    datasets: Sequence[Dataset],
    unit_m: float,
    series: bool,
    site: tuple[float, float] | None = None,
    view_doc: str = "",
) -> str:
    """The tool description the agent reads, generated from the datasets' declarations and the
    run's labeled square, `unit_m` wide; `series` when any dataset has dates, `view_doc`
    describes the `path` mode when the tool has one."""
    ds = datasets[0]
    names = list(ds.bands)
    rgb_names = list(ds.true_color or names[:3])
    rgb = ", ".join(f'"{x}"' for x in rgb_names)
    per = " per date" if series else ""
    if len(datasets) > 1:
        lines = ["dataset: the one to read, by name; omit for the default. The datasets:"]
    else:
        lines = ["The dataset:"]
    lines += [f"- {entry(d, d is ds and len(datasets) > 1, series)}" for d in datasets]
    lines.append(f"The square to label is {unit_m:g} m across, in every dataset.")
    where = (
        f"your site, lon {site[0]:.5f}, lat {site[1]:.5f}"
        if site is not None
        else "your site, the lon and lat you were given"
    )
    every = " (or a `path`, below)" if view_doc else ""
    lines.append(
        f"lon, lat: the WGS84 place to read, on every call{every}: {where}, or any other point, "
        "read the same way, e.g. to compare with a place whose class you are sure of."
    )
    lines.append(
        f"With only lon and lat: a table of every band, the mean over that square{per} "
        'with n_px, the count of valid pixels ("-" is cloud or no data). '
        "Missing pixels render black."
    )
    lines.append(
        f'bands: band names, e.g. ["{names[0]}"] or [{rgb}]; one gives one table column or '
        "a grayscale image, three give an RGB image. Omit for every band (table) or true "
        "color (image)."
    )
    lines.append(
        "buffer: meters from the location to the image edge, any width; returns an image "
        f"({OUT_PX} px a side) instead of the table, the square to label outlined in "
        "red at the center."
    )
    some = "" if all(d.time_labels for d in datasets) else ", for a dataset with dates"
    if series:
        lines.append(
            f"period{some}: "
            'dates to read, each a day ("2025-07-20": the image that holds it) or a range '
            '("2025-06-01/2025-08-31": every image in it), e.g. ["2025-05-20", "2025-07-20"]. '
            f"Omit for every date. With buffer, the dates go into one image, each a {OUT_PX} px "
            "square under its date, so ask for every date you want to compare in one call; the "
            "image grows with every date."
        )
    lines.append(
        "expression: one formula over band names with + - * / ** ( ) and abs sqrt log exp, "
        "instead of bands: one table column or a grayscale image."
    )
    if series:
        lines.append(
            f"stat{some}: collapse the table over the period to one number per band or expression: "
            f"{', '.join(ex.STATS)} (peak and trough give the date of the max and min)."
        )
    if view_doc:
        lines.append(view_doc)
    return "\n".join(lines)


def entry(d: Dataset, default: bool, series: bool) -> str:
    """One dataset as the agent reads it; every dataset, the default too, the same way."""
    parts = [f'"{d.name}"{" (default)" if default else ""}: {d.description.strip()}']
    if d.site_only:
        parts.append("Only at your site.")
    parts.append("Bands: " + "; ".join(f"{k} {v}" for k, v in d.bands.items()) + ".")
    if d.time_labels:
        parts.append(f"Dates, one image each: {', '.join(d.time_labels)}.")
    elif series:
        parts.append("One image, no dates.")
    return " ".join(parts)


def reader(
    ds: Dataset,
    ll: tuple[float, float],
    unit_m: float,
    *,
    site: bool = True,
) -> Callable:
    """The read of one dataset at one WGS84 point `ll` (lon, lat), around the labeled square
    `unit_m` wide: the labeler's site, or with `site` off any other point, which must have
    data."""
    box_m = float(unit_m)

    @functools.lru_cache(maxsize=4)
    def pixels(
        width_m: float, time_indices: tuple, names: tuple, px: int | None = None
    ) -> np.ndarray:
        with IO_LOCK:  # GDAL handles are not thread-safe; tool calls run on threads
            arr = np.asarray(ds.read(*ll, width_m, list(names), list(time_indices), px), np.float32)
        want = (len(time_indices), len(names))
        if arr.ndim != 4 or arr.shape[:2] != want:
            raise ValueError(f"read returned shape {arr.shape}, expected {want} + (H, W)")
        if not site and not np.isfinite(arr).any():
            raise ValueError(f"no {ds.name} data at lon {ll[0]:.5f}, lat {ll[1]:.5f}")
        return arr

    def width(buffer) -> float:
        b = float(buffer)
        if not b > 0:
            raise ValueError("buffer must be more than 0 m")
        return 2.0 * b

    def table(exprs: tuple[str, ...], time_indices: list[int], stat: str | None) -> str:
        names = names_in(ds, exprs)
        arr = pixels(box_m, tuple(time_indices), names)
        means = ex.nan_reduce(np.nanmean, arr, axis=(2, 3))
        series = {name: means[:, i] for i, name in enumerate(names)}
        values = {e: ex.evaluate(e, series) for e in exprs}
        if stat is not None:
            labels = ds.time_labels or []
            over = (
                f" over {labels[time_indices[0]]} to {labels[time_indices[-1]]}" if labels else ""
            )
            out = []
            for name, v in values.items():
                val = ex.collapse(v, stat)
                k = int(np.isfinite(v).sum())
                if stat in ("peak", "trough") and np.isfinite(val) and labels:
                    shown = labels[time_indices[int(val) - 1]]  # the date, not the index
                else:
                    shown = ex.fmt_value(name, val, stat)
                out.append(f"{stat} of {name}{over} = {shown} ({k} valid)")
            return "\n".join(out)
        extra: dict[str, Sequence] = {"n_px": np.isfinite(arr[:, 0]).sum(axis=(1, 2)).tolist()}
        dates = [ds.time_labels[t] for t in time_indices] if ds.time_labels else None
        return ex.series_table(values, dates, ex.fmt_value, extra)

    def images(exprs: tuple[str, ...], time_indices: list[int], w: float) -> list:
        from mcp.server.mcpserver import Image  # the server's only mcp import; `dira` stays light

        names = names_in(ds, exprs)
        tiles = tiles_of(
            ds, pixels(w, tuple(time_indices), names, OUT_PX), time_indices, exprs, names
        )
        what = "to label" if site else f"at lon {ll[0]:.5f}, lat {ll[1]:.5f}"
        box = f"the {box_m:g} m square {what} is outlined in red"
        cap = f"{ds.name}, {w:g} m across, {how(ds, exprs)}; {box}."
        if len(tiles) > 1:
            dates = ", ".join(lab for lab, _ in tiles)
            cap = f"{cap} One image, dates left to right, top to bottom: {dates}."
        elif ds.time_labels:
            cap = f"{tiles[0][0]}, {cap}"
            tiles = [("", tiles[0][1])]
        return [cap, Image(data=chips.sheet(tiles, OUT_PX, box_m / w), format="png")]

    def read(bands, buffer, period, expression, stat) -> str | list:
        stat = (stat or "").strip() or None
        if stat and not ds.time_labels:
            raise ValueError(f"{ds.name} has no time axis; omit stat")
        if buffer is None:
            what = exprs_of(bands, expression) or tuple(ds.bands)
            return table(what, time_indices_of(ds, period) or all_time_indices(ds), stat)
        if stat:
            raise ValueError("stat collapses a table; omit buffer")
        exprs, time_indices = image_args(ds, bands, expression, period)
        return images(exprs, time_indices, width(buffer))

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
    """The expressions and time indices of an image read, defaults filled in and bounds checked;
    shared by `read` with a buffer and the region views. Without `period`, every date."""
    exprs = exprs_of(bands, expression) or default_exprs(ds)
    if len(exprs) not in (1, 3):
        raise ValueError("bands must be one name (grayscale) or three (RGB)")
    time_indices = time_indices_of(ds, period)
    return exprs, time_indices if time_indices is not None else all_time_indices(ds)


def exprs_of(bands, expression) -> tuple[str, ...] | None:
    if bands and expression:
        raise ValueError("give bands or expression, not both")
    if expression:
        return (str(expression).strip(),)
    if bands:
        return tuple(str(x).strip() for x in bands)
    return None


def time_indices_of(ds: Dataset, period) -> list[int] | None:
    """The indices into `ds.time_labels` that `period` selects: a day picks the image holding
    it, a range (`start/end`) every image that overlaps it."""
    if period is None:
        return None
    if not ds.time_labels:
        raise ValueError(f"{ds.name} has no time axis; omit period")
    if isinstance(period, str):
        period = [period]
    have = [span(t) for t in ds.time_labels]
    time_indices: set[int] = set()
    for q in period:
        a, b = span(str(q))
        hit = [i for i, (s, e) in enumerate(have) if s <= b and a <= e]
        if not hit:
            raise ValueError(
                f"no {ds.name} image on {q}: its dates are {', '.join(ds.time_labels)}"
            )
        time_indices |= set(hit)
    if not time_indices:
        raise ValueError("period must hold at least one date")
    return sorted(time_indices)


def all_time_indices(ds: Dataset) -> list[int]:
    return list(range(len(ds.time_labels))) if ds.time_labels else [0]


def clearest_time_index(ds: Dataset, ll: tuple[float, float], width_m: float) -> int:
    """The time step with the most data in the square `width_m` wide around the WGS84 point
    (lon, lat), the latest among ties: the one step a single image shows. 0 for static data."""
    if not ds.time_labels:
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
    time_indices: Sequence[int],
    exprs: Sequence[str],
    names: Sequence[str],
) -> list[tuple[str, np.ndarray]]:
    """One RGB tile per time step of `arr`, whose bands are `names`."""
    fixed = ds.stretch if tuple(exprs) == tuple(ds.true_color or ()) else None
    tiles = []
    for k, t in enumerate(time_indices):
        bands = {name: arr[k, i] for i, name in enumerate(names)}
        planes = np.stack([ex.evaluate(e, bands) for e in exprs])
        lab = ds.time_labels[t] if ds.time_labels else ""
        tiles.append((lab, chips.to_rgb(planes, fixed)))
    return tiles


def tools(
    datasets: Sequence[Dataset],
    unit_m: float,
    site: tuple[float, float] | None = None,
    explorer=None,
) -> dict[str, Callable]:
    """The `read` tool over a pipeline's datasets (`Pipeline.datasets`, imagery first) and its
    labeled square (`Pipeline.unit_m`). Every
    call names its place, with `lon` and `lat`, and the job's `Places` (`site` its site) decides
    whether it may read there; `read.places` is that list, for the claim and
    the pin to change. An `explorer` (`dira.spatial.Explorer`) adds views: `path`
    alone calls `view(path, dataset, bands, expression, period)`, which moves the job to that
    view and shows it, and `path` with `x` and `y` reads the spot `lonlat(path, x, y)` names, as
    `doc()` describes."""
    ds = datasets[0]
    by_name = {d.name: d for d in datasets}
    if len(by_name) < len(datasets):
        raise ValueError(f"two datasets share a name: {[d.name for d in datasets]}")
    places = Places(unit_m)
    if site is not None:
        places.site(*site)
    at: dict = {}  # the site's readers, kept apart so other places never evict them

    @functools.lru_cache(maxsize=4)  # each reader keeps up to four arrays
    def elsewhere(name: str, ll: tuple[float, float]) -> Callable:
        return reader(by_name[name], ll, unit_m, site=False)

    def at_site(d: Dataset, ll: tuple[float, float]) -> Callable:
        if at.get("center") != places.center:
            at.clear()
            at["center"] = places.center
        if d.name not in at:
            at[d.name] = reader(d, ll, unit_m)
        return at[d.name]

    def read(
        lon: float | None = None,
        lat: float | None = None,
        dataset: str | None = None,
        path: str | None = None,
        x: float | None = None,
        y: float | None = None,
        bands: list[str] | None = None,
        buffer: float | None = None,
        period: list[str] | None = None,
        expression: str | None = None,
        stat: str | None = None,
    ) -> str | list:
        d = by_name.get(dataset or ds.name)
        if d is None:
            raise ValueError(f"dataset must be one of {list(by_name)}")
        spot = None
        if path is not None and explorer is not None:
            if lon is not None or lat is not None:
                raise ValueError("give one place: lon and lat, or a path")
            if x is None and y is None:
                return explorer.view(path, d, bands, expression, period)
            if x is None or y is None:
                raise ValueError("give both x and y, percent of the view, with the path")
            lon, lat = explorer.lonlat(path, x, y)
            spot = f'x {x:g}, y {y:g} of view "{path}" is lon {lon:.5f}, lat {lat:.5f}.'
        elif x is not None or y is not None:
            raise ValueError("x and y are percent of a view: give its path with them")
        if (lon is None) != (lat is None):
            raise ValueError("give both lon and lat: " + places.where(d))
        if lon is None or lat is None:
            how = "lon and lat, or a path" if explorer is not None else "lon and lat"
            raise ValueError(f"give a place, {how}: " + places.where(d))
        ll, kind = places.resolve(d, point(lon, lat))
        fn = at_site(d, ll) if kind == "site" else elsewhere(d.name, ll)
        out = fn(bands, buffer, period, expression, stat)
        if spot is None:
            return out
        return [f"{spot} {out[0]}", *out[1:]] if isinstance(out, list) else f"{spot}\n{out}"

    series = any(d.time_labels for d in datasets)
    view_doc = explorer.doc(series) if explorer is not None else ""
    read.__doc__ = describe(datasets, unit_m, series, site, view_doc)
    read.places = places  # type: ignore
    drop: set[str] = set()
    if len(datasets) == 1:
        drop.add("dataset")
    if explorer is None:
        drop |= {"path", "x", "y"}
    if not series:
        drop |= {"period", "stat"}
    sig = inspect.signature(read)  # the MCP schema is built from __signature__
    params = [p for n, p in sig.parameters.items() if n not in drop]
    if explorer is None:  # without a `path` the place is required
        req = {"lon", "lat"}
        params = [p.replace(default=p.empty) if p.name in req else p for p in params]
    read.__signature__ = sig.replace(parameters=params)  # type: ignore
    return {"read": read}
