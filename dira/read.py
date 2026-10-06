# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The one `read` MCP tool over a pipeline's `dira.dataset.Dataset`s, and the panel renderer.

One API for every pipeline: `lon` and `lat` name the place, `dataset` the dataset (the
pipeline's imagery first, then any extra such as a basemap), `bands` or an `expression` choose what
to read, `buffer` turns the answer from numbers at the place into an image around it, `period` and
`stat` select and collapse dates. Every call names its place, and the job's `Places` (its
allow list) decides whether it may read there: its site, an open practice place, and with
`[ablation] at` any other point for a dataset that is not `site_only`. Parameters no dataset of
the pipeline can serve (one dataset, no time axis), or that the run's `[ablation]` withholds
(`zoom`: one fixed image instead of `buffer`; `bands`: true color only; `timeseries`: the clearest
step only), are left out of the tool's signature and its description.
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
import math
from collections.abc import Callable, Sequence

import numpy as np

from dira import chips, render
from dira import expr as ex
from dira.dataset import IO_LOCK, Dataset, span

OUT_PX = 448
TOOL_NAMES = ("read",)
BUFFER_UNITS = 100  # the largest buffer, in units: a safety bound on the read, not a menu
MAX_IMAGES = 4  # dates in the one image a labeler without tools receives
CLEAR_PX = 32  # pixels per side of the read that finds a square's clearest date


def max_buffer(ds: Dataset) -> float:
    return BUFFER_UNITS * float(ds.unit_m)


def near(a: tuple[float, float], b: tuple[float, float], m: float) -> bool:
    """Two WGS84 points at most `m` meters apart (equirectangular, for distances of a few units)."""
    dx = (a[0] - b[0]) * 111_320.0 * math.cos(math.radians((a[1] + b[1]) / 2))
    dy = (a[1] - b[1]) * 110_540.0
    return math.hypot(dx, dy) <= m


class Places:
    """Where one job's `read` may go, its allow list. The site (the held task's unit, set by a
    claim, a pin or a defend) takes every dataset but the practice imagery; an open practice
    place (`dira.practice`) takes the practice imagery only; with `anywhere` (`[ablation] at`),
    any other point takes every dataset that is not `site_only`. A point within one unit of the
    site or the practice place reads that place."""

    def __init__(self, ds: Dataset, anywhere: bool = True, practice: Dataset | None = None):
        self.ds, self.anywhere, self.practice = ds, anywhere, practice
        self.unit: int | None = None
        self.center: tuple[float, float] | None = None  # the site's WGS84 point
        self.place: tuple[float, float] | None = None

    def site(self, unit: int) -> None:
        self.unit, self.center = int(unit), self.ds.center(int(unit))

    def resolve(self, d: Dataset, ll: tuple[float, float]) -> tuple[tuple[float, float], str]:
        """The point to read and what it is: "site", "practice" or "away"; a ValueError naming
        the places this job may read when the list refuses it."""
        m, only = float(self.ds.unit_m), self.practice
        if self.place is not None and only is not None and near(ll, self.place, m):
            if d is not only:
                raise ValueError(f"at the practice place, read dataset {only.name!r} only")
            return self.place, "practice"
        if d is only:
            raise ValueError(f"{d.name} reads only at an open practice place")
        if self.center is not None and near(ll, self.center, m):
            return self.center, "site"
        if self.anywhere and not d.site_only:
            return ll, "away"
        raise ValueError(self.where(d))

    def where(self, d: Dataset) -> str:
        if self.center is None:
            return "no place to read yet: claim a task with `claim_task` first"
        lon, lat = self.center
        out = f"read {d.name} at your site, lon {lon:.5f}, lat {lat:.5f}"
        if self.place is not None:
            out += f", or the practice imagery at lon {self.place[0]:.5f}, lat {self.place[1]:.5f}"
        return out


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
    practice: str | None = None,
) -> str:
    """The tool description the agent reads, generated from the datasets' declarations;
    `view_doc` describes the `path` mode when the tool has one. With `zoom` off the only image
    is `patch_m` wide (`image: true`); with `bands` off there is no band choice; with
    `timeseries` off a stack reads at its clearest date only; with `at` off every call reads at
    the site (or an open practice place). `practice` names the dataset served only at a
    practice place."""
    ds, *others = datasets
    names = list(ds.bands)
    rgb_names = list(ds.true_color or names[:3])
    rgb = ", ".join(f'"{x}"' for x in rgb_names)
    box = f"{ds.unit_m:g} m square"
    series = bool(ds.times) and timeseries
    per = " per date" if series else ""
    when = " at the clearest date" if ds.times and not timeseries else ""
    lines = [ds.description.strip()]
    if others:

        def only(d: Dataset) -> str:
            if d.name == practice:
                return " Only at a practice place (`practice`)."
            return " Only at your site." if d.site_only else ""

        alt = "; ".join(
            f'"{d.name}": {d.description.strip()}{only(d)} Bands: {", ".join(d.bands)}'
            for d in others
        )
        lines.append(f'dataset: "{ds.name}" (default) or {alt}.')
    ll = ds.lonlat(int(unit)) if unit is not None else None
    site = (
        f"your site, lon {ll[0]:.5f}, lat {ll[1]:.5f}"
        if ll is not None
        else "your site, the lon and lat on the line of the task you claim with `claim_task`"
    )
    where = f"lon, lat: the WGS84 place to read, on every call: {site}"
    if at:
        where += (
            ", or any other point, read the same way, e.g. to compare with a place whose class "
            "you are sure of"
        )
    lines.append(where + ".")
    if bands:
        lines.append("Bands: " + "; ".join(f"{k} {v}" for k, v in ds.bands.items()) + ".")
    else:
        shown = "; ".join(f"{k} {ds.bands[k]}" for k in rgb_names if k in ds.bands)
        lines.append(f"Bands: {shown}; true color only.")
    if series:
        lines.append(f"Dates, one image each: {', '.join(ds.times)}.")
    what = "every band" if bands else "the true-color bands"
    table_when = "" if series else when
    lines.append(
        f"With only lon and lat: a table of {what}, the mean over the {box}{per}{table_when} with "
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
            'period: dates to read, each a day ("2025-07-20": the image that holds it) or a range '
            '("2025-06-01/2025-08-31": every image in it), e.g. ["2025-05-20", "2025-07-20"]; an '
            "image shows the dates side by side, so ask for every date you want to compare in one "
            "call. Omit for every date."
        )
    if bands:
        lines.append(
            "expression: one formula over band names with + - * / ** ( ) and abs sqrt log exp, "
            "instead of bands: one table column or a grayscale image."
        )
    if series:
        lines.append(
            "stat: collapse the table over the period to one number per band or expression: "
            f"{', '.join(ex.STATS)} (peak and trough give the date of the max and min)."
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
            times = ds.times or []
            over = f" over {times[rows[0]]} to {times[rows[-1]]}" if times else ""
            out = []
            for name, v in values.items():
                val = ex.collapse(v, stat)
                k = int(np.isfinite(v).sum())
                if stat in ("peak", "trough") and np.isfinite(val) and times:
                    shown = times[rows[int(val) - 1]]  # the date, not the row
                else:
                    shown = ex.fmt_value(name, val, stat)
                out.append(f"{stat} of {name}{over} = {shown} ({k} valid)")
            return "\n".join(out)
        extra: dict[str, Sequence] = {"n_px": np.isfinite(arr[:, 0]).sum(axis=(1, 2)).tolist()}
        dates = [ds.times[t] for t in rows] if ds.times else None
        return ex.series_table(values, dates, ex.fmt_value, extra)

    def images(exprs: tuple[str, ...], rows: list[int], w: float) -> list:
        from mcp.server.mcpserver import Image  # the server's only mcp import; `dira` stays light

        names = names_in(ds, exprs)
        tiles = tiles_of(ds, pixels(w, tuple(rows), names), rows, exprs, names)
        what = "to label" if site else f"at lon {ll[0]:.5f}, lat {ll[1]:.5f}"
        box = f"the {box_m:g} m square {what} is outlined in red"
        cap = f"{ds.name}, {w:g} m across, {how(ds, exprs)}; {box}."
        if len(tiles) > 1:
            dates = ", ".join(lab for lab, _ in tiles)
            cap = f"{cap} One image, dates left to right, top to bottom: {dates}."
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
            period = [ds.times[clearest()]] if ds.times else None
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
    shared by `read` with a buffer and the region views. Without `period`, every date."""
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
    """The rows of `ds.times` that `period` selects: a day picks the image holding it, a range
    (`start/end`) every image that overlaps it."""
    if period is None:
        return None
    if not ds.times:
        raise ValueError(f"{ds.name} has no time axis; omit period")
    if isinstance(period, str):
        period = [period]
    have = [span(t) for t in ds.times]
    rows: set[int] = set()
    for q in period:
        a, b = span(str(q))
        hit = [i for i, (s, e) in enumerate(have) if s <= b and a <= e]
        if not hit:
            raise ValueError(f"no {ds.name} image on {q}: its dates are {', '.join(ds.times)}")
        rows |= set(hit)
    if not rows:
        raise ValueError("period must hold at least one date")
    return sorted(rows)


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
        lab = ds.times[t] if ds.times else ""
        tiles.append((lab, chips.to_rgb(planes, fixed)))
    return tiles


def patch_rows(ds: Dataset, ll: tuple[float, float], width_m: float) -> list[int]:
    """The dates a labeler without tools sees: for a stack, `MAX_IMAGES` of them spread evenly
    over the series, the clearest among them; one image for a static image."""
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
        dates = ", ".join(lab for lab, _ in tiles)
        cap = f"{cap} One image, dates left to right, top to bottom: {dates}."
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
    practice: Dataset | None = None,
) -> dict[str, Callable]:
    """The `read` tool over a pipeline's datasets (`Pipeline.datasets`, imagery first). Every
    call names its place with `lon` and `lat`, and the job's `Places` (`unit` its site, `at` its
    `anywhere`) decides whether it may read there; `read.places` is that list, for the claim,
    the pin, the defend and the practice tools to change. An
    `explorer` (`dira.spatial.Explorer`) adds the explore holder's extras: `beside(unit,
    width_m)` may return `(class grid, classes, palette)` so an image at the site shows the map
    beside the imagery (single-step images only), and `view(path, bands, expression, period)`
    serves the `path` mode that `doc()` describes, instead of a place. `practice` is the
    imagery of a `dira.core.Practice`, served only at an open practice place. The keyword flags
    are the `[ablation]` switches: a parameter they withhold leaves the signature, so the schema
    the model sees has no trace of it; `patch_units` is the half-width, in units, of the one
    image `zoom` off allows."""
    ds = datasets[0]
    every = [*datasets, *([practice] if practice is not None else [])]
    by_name = {d.name: d for d in every}
    if len(by_name) < len(every):
        raise ValueError(f"two datasets share a name: {[d.name for d in every]}")
    use_zoom, use_bands, use_series = zoom, bands, timeseries
    patch_m = float(patch_units) * float(ds.unit_m)
    beside = explorer.beside if explorer is not None else None
    places = Places(ds, at, practice)
    if unit is not None:
        places.site(unit)
    site: dict = {}  # the site's readers, kept apart so other places never evict them

    make = functools.partial(
        reader, zoom=use_zoom, bands=use_bands, timeseries=use_series, patch_m=patch_m
    )

    @functools.lru_cache(maxsize=4)  # each reader keeps up to four arrays
    def elsewhere(name: str, ll: tuple[float, float], kind: str) -> Callable:
        return make(by_name[name], ll, site=kind == "practice")

    def at_site(d: Dataset, ll: tuple[float, float]) -> Callable:
        if site.get("unit") != places.unit:
            site.clear()
            site["unit"] = places.unit
        if d.name not in site:
            side = functools.partial(beside, places.unit) if d is ds and beside else None
            site[d.name] = make(d, ll, side)
        return site[d.name]

    def read(
        lon: float | None = None,
        lat: float | None = None,
        dataset: str | None = None,
        path: str | None = None,
        bands: list[str] | None = None,
        buffer: float | None = None,
        image: bool | None = None,
        period: list[str] | None = None,
        expression: str | None = None,
        stat: str | None = None,
    ) -> str | list:
        if not use_bands:
            bands, expression = None, None
        if not use_series:
            period = None
        if path is not None and explorer is not None:
            if lon is not None or lat is not None:
                raise ValueError("give path or lon and lat, not both")
            return explorer.view(path, bands, expression, period)
        d = by_name.get(dataset or ds.name)
        if d is None:
            raise ValueError(f"dataset must be one of {list(by_name)}")
        if lon is None or lat is None:
            raise ValueError("give lon and lat: " + places.where(d))
        ll, kind = places.resolve(d, point(lon, lat))
        fn = at_site(d, ll) if kind == "site" else elsewhere(d.name, ll, kind)
        return fn(bands, buffer, period, expression, stat, image)

    view_doc = ""
    if explorer is not None:
        view_doc = explorer.doc(zoom=use_zoom, bands=use_bands, timeseries=use_series)
    read.__doc__ = describe(
        every,
        unit,
        view_doc,
        zoom=use_zoom,
        bands=use_bands,
        timeseries=use_series,
        at=places.anywhere,
        patch_m=2 * patch_m,
        practice=practice.name if practice is not None else None,
    )
    read.places = places  # type: ignore
    drop = {"image" if use_zoom else "buffer"}
    if len(every) == 1:
        drop.add("dataset")
    if explorer is None:
        drop.add("path")
    if not ds.times or not use_series:
        drop |= {"period", "stat"}
    if not use_bands:
        drop |= {"bands", "expression"}
    sig = inspect.signature(read)  # the MCP schema is built from __signature__
    params = [p for n, p in sig.parameters.items() if n not in drop]
    if explorer is None:  # without a `path` mode the place is required
        req = {"lon", "lat"}
        params = [p.replace(default=p.empty) if p.name in req else p for p in params]
    read.__signature__ = sig.replace(parameters=params)  # type: ignore
    return {"read": read}
