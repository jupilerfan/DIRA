# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Sequence

import numpy as np
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError

from dira import expr as ex
from dira import labels as lab
from dira import render
from dira.core import colors_for
from dira.dataset import IO_LOCK, Dataset, box_at
from dira.job import Job
from dira.layout import Box, wgs84
from dira.view import View

OUT_PX = render.OUT_PX
LISTED = 60


def width(buffer) -> float:
    try:
        b = float(buffer)
    except (TypeError, ValueError):
        raise ValueError("buffer must be a number of meters") from None
    if not b > 0:
        raise ValueError("buffer must be more than 0 m")
    return 2.0 * b


def describe(
    datasets: Sequence[Dataset], unit_m: float, dates: dict[str, list[str]], px: int = OUT_PX
) -> str:
    series = any(dates.values())
    ds = datasets[0]
    names = list(ds.bands)
    rgb = ", ".join(f'"{x}"' for x in (ds.color if len(ds.color) == 3 else names[:3]))
    q = px // 4
    lines = ["Read imagery, or the labels, at a place or in your current view."]
    if len(datasets) > 1:
        lines.append("dataset: the one to read, by name; omit for the default. The datasets:")
    else:
        lines.append("The dataset:")
    lines += [f"- {entry(d, d is ds and len(datasets) > 1, dates[d.name])}" for d in datasets]
    lines.append('dataset="labels" lists the labels and notes in your current view, with ids.')
    lines.append(
        "Where to read, one of:\n"
        f"- lon, lat: a table of every band, the mean over the {unit_m:g} m square there, with "
        'n_px, the count of valid pixels ("-" is cloud or no data).\n'
        f"- lon, lat, buffer: an image ({px} px) of the square from the place to buffer meters "
        "on each side. It becomes your current view.\n"
        "- view=[west, south, east, north] in degrees: an image of that box; your new view.\n"
        f"- zoom=[left, top, right, bottom] in pixels of your view: on a {px} px view, "
        f"[{q}, {q}, {3 * q}, {3 * q}] zooms in, [{-2 * q}, {-2 * q}, {6 * q}, {6 * q}] zooms out, "
        f"[{2 * q}, 0, {6 * q}, {4 * q}] moves half a view east.\n"
        "- x, y: the table at that pixel of your view, from its top-left corner.\n"
        "- nothing: your current view again, e.g. with other bands, an expression or dates."
    )
    lines.append(
        f'bands: band names, e.g. ["{names[0]}"] or [{rgb}]; one gives a gray image, three RGB. '
        "expression: one formula over band names with + - * / ** ( ) and abs sqrt log exp, in "
        "place of bands. A view keeps its bands, expression and dates until you give others."
    )
    if series:
        lines.append(
            'period: dates, each a day ("2025-07-20") or a range ("2025-06-01/2025-08-31"); '
            "omit for every date. An image shows one panel for each date. "
            f"stat collapses a table over the dates: {', '.join(ex.STATS)}."
        )
    lines.append(
        'overlay=["labels"] draws the labels and notes in your view on the image, with their '
        "ids. The red square on every image is your pick."
    )
    return "\n".join(lines)


def entry(d: Dataset, default: bool, dates: list[str]) -> str:
    parts = [f'"{d.name}"{" (default)" if default else ""}: {d.description.strip()}']
    parts.append("Bands: " + "; ".join(f"{k} {v}" for k, v in d.bands.items()) + ".")
    parts.append(f"Dates: {', '.join(dates)}." if dates else "One image, no dates.")
    return " ".join(parts)


def pixels(ds: Dataset, box: Box, dates, names, w=None, h=None) -> tuple[np.ndarray, list[str]]:
    with IO_LOCK:
        arr, labels = ds.read(box, list(names), dates, width=w, height=h)
    return np.asarray(arr, np.float32), [str(x) for x in labels]


def planes(ds: Dataset, box: Box, exprs, dates, w: int, h: int) -> tuple[list, list[str]]:
    names = names_in(ds, exprs)
    arr, labels = pixels(ds, box, dates, names, w, h)
    out = [
        np.stack([ex.evaluate(e, {n: arr[k, i] for i, n in enumerate(names)}) for e in exprs])
        for k in range(len(labels))
    ]
    return out, labels


def table(ds: Dataset, ll: tuple[float, float], unit_m: float, crs, exprs, dates, stat):
    names = names_in(ds, exprs)
    arr, labels = pixels(ds, box_at(crs, *ll, unit_m), dates, names)
    if not np.isfinite(arr).any():
        raise ValueError(f"no {ds.name} data at lon {ll[0]:.6f}, lat {ll[1]:.6f}")
    means = ex.nan_reduce(np.nanmean, arr, axis=(2, 3))
    series = {name: means[:, i] for i, name in enumerate(names)}
    values = {e: ex.evaluate(e, series) for e in exprs}
    head = f"{ds.name} at lon {ll[0]:.6f}, lat {ll[1]:.6f}"
    dated = any(labels)
    if stat is not None:
        out = [head]
        for name, v in values.items():
            val = ex.collapse(v, stat)
            k = int(np.isfinite(v).sum())
            if stat in ("peak", "trough") and np.isfinite(val) and dated:
                shown = labels[int(val) - 1]
            else:
                shown = ex.fmt_value(val, stat)
            out.append(f"{stat} of {name} = {shown} ({k} valid)")
        return "\n".join(out)
    extra = {"n_px": np.isfinite(arr[:, 0]).sum(axis=(1, 2)).tolist()}
    return head + "\n" + ex.series_table(values, labels if dated else None, ex.fmt_value, extra)


def point(lon, lat) -> tuple[float, float]:
    try:
        x, y = float(lon), float(lat)
    except (TypeError, ValueError):
        raise ValueError("lon and lat must be numbers") from None
    if not (-180 <= x <= 180 and -90 <= y <= 90):
        raise ValueError(f"lon {x}, lat {y} is not a WGS84 point")
    return x, y


def exprs_of(bands, expression) -> tuple[str, ...] | None:
    if bands and expression:
        raise ValueError("give bands or expression, not both")
    if expression:
        return (str(expression).strip(),)
    if bands:
        return tuple(str(x).strip() for x in bands)
    return None


def names_in(ds: Dataset, exprs: Sequence[str]) -> tuple[str, ...]:
    used: set[str] = set()
    for e in exprs:
        used |= ex.names(e)
    unknown = sorted(used - set(ds.bands))
    if unknown:
        raise ValueError(f"unknown name {unknown[0]!r}; bands are {', '.join(ds.bands)}")
    names = tuple(b for b in ds.bands if b in used)
    return names or (next(iter(ds.bands)),)


def default_exprs(ds: Dataset) -> tuple[str, ...]:
    return tuple(ds.color) if len(ds.color) in (1, 3) else (next(iter(ds.bands)),)


def how(ds: Dataset, exprs: Sequence[str]) -> str:
    if len(exprs) == 3 and tuple(exprs) == tuple(ds.color):
        return "true color"
    return f"RGB = {', '.join(exprs)}" if len(exprs) == 3 else f"gray = {exprs[0]}"


def to_pixels(view: View, geom) -> list[tuple[float, float]]:
    coords = np.asarray(geom.exterior.coords[:-1] if geom.geom_type == "Polygon" else geom.coords)
    xs, ys = view.pixel(coords[:, 0], coords[:, 1])
    return list(zip(xs.tolist(), ys.tolist()))


def overlay_shapes(job: Job, view: View, df) -> list[tuple]:
    classes = job.pipeline.classes
    colors = dict(zip(classes, colors_for(classes, job.pipeline.colors)))
    out = []
    for r in df.to_dict("records"):
        geom = r["geometry"]
        if geom.geom_type not in ("Point", "Polygon"):
            continue
        color = colors.get(r["label"], render.NOTE)
        kind = "point" if geom.geom_type == "Point" else "polygon"
        out.append((kind, to_pixels(view, geom), color, r["id"]))
    return out


def image(job: Job, d: Dataset, bands, expression, period, overlay) -> list:
    view = job.current()
    box = view.box
    same = d is job.data
    exprs = exprs_of(bands, expression) or (job.exprs if same and job.exprs else default_exprs(d))
    if len(exprs) not in (1, 3):
        raise ValueError("bands must be one name (gray) or three (RGB)")
    dates = period if period is not None else (job.dates if same else None)
    west, south, east, north = box.bounds
    wm, hm = east - west, north - south
    w, h = view.size()
    layers, labels = planes(d, box, exprs, dates, w, h)
    pick = to_pixels(view, job.square) if job.square is not None else None
    shown = lab.in_view(job) if overlay else None
    shapes = overlay_shapes(job, view, shown) if shown is not None else []
    stack = np.stack(layers)
    limits = render.limits(stack)
    tiles = []
    for label, p in zip(labels, layers):
        img = render.Image.fromarray(render.to_rgb(p, limits))
        render.paint(img, shapes, pick)
        tiles.append((label, np.asarray(img)))
    job.data, job.exprs, job.dates = d, tuple(exprs), dates
    lon0, lat0, lon1, lat1 = wgs84(box)
    when = f" · {', '.join(labels)}" if any(labels) else ""
    cover = float(np.isfinite(stack).all(axis=1).mean())
    cap = [
        f"{d.name} · {how(d, exprs)}{when} · {w} x {h} px · {wm:.4g} x {hm:.4g} m · "
        f"{wm / w:.3g} m per pixel · data on {cover:.0%} of the view",
        f"view {lon0:.6f}, {lat0:.6f}, {lon1:.6f}, {lat1:.6f} (west, south, east, north)",
        "x and y are pixels of the image, from its top-left corner"
        + (", in any panel" if len(labels) > 1 else "")
        + ".",
    ]
    if job.pick is not None:
        px, py = view.pixel(job.pick.lon, job.pick.lat)
        cap.append(f"Your pick (red square) is at x {px:.0f}, y {py:.0f}.")
    if shown is not None:
        n = Counter(r or "note" for r in shown["label"])
        cap.append(f"labels in view: {', '.join(f'{k} {v}' for k, v in n.most_common()) or 'none'}")
    return ["\n".join(cap), Image(data=render.png(render.sheet(tiles)), format="png")]


def listing(job: Job) -> str:
    view = job.current()
    df = lab.in_view(job)
    out = [f"labels: {len(df)} in your view"]
    for r in df.head(LISTED).to_dict("records"):
        g = r["geometry"]
        x, y = view.pixel(g.centroid.x, g.centroid.y)
        what = r["label"] or "note"
        note = f' "{r["note"]}"' if r["note"] else ""
        kind = g.geom_type.lower()
        at = f"x {x:.0f}, y {y:.0f}"
        out.append(f"{r['id']} · {what} · {kind} at {at}{note}")
    if len(df) > LISTED:
        out.append(f"+{len(df) - LISTED} more; zoom in to see them")
    return "\n".join(out)


def tool(job: Job, datasets: Sequence[Dataset]):
    by_name = {d.name: d for d in datasets}
    if len(by_name) < len(datasets):
        raise ValueError(f"two datasets share a name: {[d.name for d in datasets]}")
    if "labels" in by_name:
        raise ValueError('"labels" is the name of the labels; give the dataset another name')
    dated = {d.name: d.dates() for d in datasets}

    def read(
        dataset: str | None = None,
        lon: float | None = None,
        lat: float | None = None,
        buffer: float | None = None,
        view: list[float] | None = None,
        zoom: list[float] | None = None,
        x: float | None = None,
        y: float | None = None,
        bands: list[str] | None = None,
        expression: str | None = None,
        period: list[str] | None = None,
        stat: str | None = None,
        overlay: list[str] | None = None,
    ) -> str | list:
        with job.lock:
            if (lon is None) != (lat is None):
                raise ValueError("give both lon and lat")
            if (x is None) != (y is None):
                raise ValueError("give both x and y, pixels of your view")
            if overlay and list(overlay) != ["labels"]:
                raise ValueError('overlay takes ["labels"]')
            stat = (stat or "").strip() or None
            if dataset == "labels":
                before = job.view
                try:
                    if view is not None:
                        job.view = View.of(job.crs, view, job.image_px)
                    if zoom is not None:
                        job.view = job.current().zoom(zoom)
                    return listing(job)
                except Exception:
                    job.view = before
                    raise
            d = by_name.get(dataset) if dataset else job.data
            if d is None:
                raise ValueError(f"dataset must be one of {[*by_name, 'labels']}")
            if stat and not dated[d.name]:
                raise ValueError(f"{d.name} has no dates; omit stat")
            ll = point(lon, lat) if lon is not None and buffer is None else None
            if x is not None:
                ll = job.current().point(x, y)
            if ll is not None:
                what = exprs_of(bands, expression) or tuple(d.bands)
                return table(d, ll, job.unit_m, job.crs, what, period, stat)
            if stat:
                raise ValueError("stat collapses a table: give lon and lat, or x and y")
            if job.images_left == 0:
                raise ToolError("Image budget used up. Finish with the evidence you have.")
            before = job.view
            try:
                if lon is not None:
                    job.view = View.at(job.crs, *point(lon, lat), width(buffer), job.image_px)
                elif view is not None:
                    job.view = View.of(job.crs, view, job.image_px)
                if zoom is not None:
                    job.view = job.current().zoom(zoom)
                out = image(job, d, bands, expression, period, overlay)
            except Exception:
                job.view = before
                raise
            if job.images_left is not None:
                job.images_left -= 1
                out[0] += f"\nImages left: {job.images_left}."
            return out

    read.__doc__ = describe(datasets, job.unit_m, dated, job.image_px)
    drop = set() if any(dated.values()) else {"period", "stat"}
    sig = inspect.signature(read)
    params = [p for n, p in sig.parameters.items() if n not in drop]
    setattr(read, "__signature__", sig.replace(parameters=params))
    return read
