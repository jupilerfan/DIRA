# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import inspect
import threading
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import shapely
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from shapely.geometry import Point, Polygon
from shapely.geometry import box as rectangle
from shapely.ops import transform

from dira import expr as ex
from dira import labels as lab
from dira import render
from dira.core import colors_for
from dira.dataset import IO_LOCK, Dataset, box_at
from dira.layout import Box, transformer, wgs84

if TYPE_CHECKING:
    from dira.core import Pipeline
    from dira.samplers import Pick

OUT_PX = render.OUT_PX
LISTED = 60
NO_VIEW = "no view yet: give lon, lat and buffer, or view"


class JobView:
    def __init__(
        self,
        pipeline: Pipeline,
        pick: Pick | None,
        labels: list[Path],
        own: Path | None = None,
        budget: int | None = None,
    ):
        self.pipeline, self.pick, self.own = pipeline, pick, own
        self.crs, self.unit_m = pipeline.region.crs, pipeline.unit_m
        frames = [f for f in (lab.load(p) for p in labels) if len(f)]
        self.committed = pd.concat(frames, ignore_index=True) if frames else lab.empty()
        self.box: Box | None = None
        self.square = None
        if pick is not None:
            self.box = box_at(self.crs, pick.lon, pick.lat, 2 * float(pick.buffer or 0))
            self.square = lab.pick_square(pick.lon, pick.lat, self.unit_m, self.crs)
        self.data: Dataset = pipeline.dataset
        self.exprs: tuple[str, ...] | None = None
        self.dates: list[str] | None = None
        self.images_left = budget
        self.lock = threading.Lock()

    def bounds(self) -> tuple[float, float, float, float]:
        if self.box is None:
            raise ValueError(NO_VIEW)
        return self.box.bounds

    def size(self) -> tuple[int, int]:
        west, south, east, north = self.bounds()
        return render.size_for(east - west, north - south)

    def ground(self, x, y) -> tuple[float, float]:
        west, south, east, north = self.bounds()
        w, h = self.size()
        return west + (east - west) * float(x) / w, north - (north - south) * float(y) / h

    def point(self, x, y) -> tuple[float, float]:
        lon, lat = transformer(self.crs, "EPSG:4326").transform(*self.ground(x, y))
        return float(lon), float(lat)

    def pixel(self, lon, lat):
        west, south, east, north = self.bounds()
        w, h = self.size()
        gx, gy = transformer("EPSG:4326", self.crs).transform(lon, lat)
        return (gx - west) * w / (east - west), (north - gy) * h / (north - south)

    def zoom(self, z) -> None:
        if not isinstance(z, (list, tuple)) or len(z) != 4 or not (z[0] < z[2] and z[1] < z[3]):
            raise ValueError("zoom is [left, top, right, bottom] in pixels of your view")
        self.box = Box(self.crs, (*self.ground(z[0], z[3]), *self.ground(z[2], z[1])))

    def go(self, view) -> None:
        if not isinstance(view, (list, tuple)) or len(view) != 4:
            raise ValueError("view is [west, south, east, north] in degrees")
        bounds = transformer("EPSG:4326", self.crs).transform_bounds(*[float(v) for v in view])
        self.box = Box(self.crs, bounds)

    def shape(self, shape):
        to_wgs84 = transformer(self.crs, "EPSG:4326").transform
        w, h = self.size()

        def corner(xy) -> tuple[float, float]:
            if not isinstance(xy, (list, tuple)) or len(xy) != 2:
                raise ValueError(f"{xy!r} is not [x, y], pixels of your view")
            if not (0 <= xy[0] <= w and 0 <= xy[1] <= h):
                raise ValueError(f"{xy!r} is outside your view: x 0 to {w}, y 0 to {h}")
            return self.ground(*xy)

        if shape is None:
            return transform(to_wgs84, rectangle(*self.bounds()))
        if isinstance(shape, (list, tuple)) and shape and not isinstance(shape[0], (list, tuple)):
            return transform(to_wgs84, Point(corner(shape)))
        if not isinstance(shape, (list, tuple)) or len(shape) < 3:
            raise ValueError("a polygon is [[x, y], ...] with 3 corners or more")
        poly = shapely.make_valid(Polygon([corner(c) for c in shape]))
        parts = [
            g for g in getattr(poly, "geoms", [poly]) if g.geom_type == "Polygon" and g.area > 0
        ]
        if not parts:
            raise ValueError("these corners make no polygon: give 3 or more in order")
        return transform(to_wgs84, max(parts, key=lambda g: g.area))

    def labels(self) -> pd.DataFrame:
        if self.box is None:
            raise ValueError(NO_VIEW)
        own = lab.load(self.own) if self.own else lab.empty()
        df = pd.concat([f for f in (self.committed, own) if len(f)] or [lab.empty()])
        df = df.reset_index(drop=True)
        hit = shapely.intersects(np.asarray(df["geometry"]), rectangle(*wgs84(self.box)))
        return df[hit].reset_index(drop=True)


def width(buffer) -> float:
    try:
        b = float(buffer)
    except (TypeError, ValueError):
        raise ValueError("buffer must be a number of meters") from None
    if not b > 0:
        raise ValueError("buffer must be more than 0 m")
    return 2.0 * b


def describe(datasets: Sequence[Dataset], unit_m: float, dates: dict[str, list[str]]) -> str:
    series = any(dates.values())
    ds = datasets[0]
    names = list(ds.bands)
    rgb = ", ".join(f'"{x}"' for x in (ds.color if len(ds.color) == 3 else names[:3]))
    q = OUT_PX // 4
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
        f"- lon, lat, buffer: an image ({OUT_PX} px) of the square from the place to buffer meters "
        "on each side. It becomes your current view.\n"
        "- view=[west, south, east, north] in degrees: an image of that box; your new view.\n"
        f"- zoom=[left, top, right, bottom] in pixels of your view: on a {OUT_PX} px view, "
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


def to_pixels(view: JobView, geom) -> list[tuple[float, float]]:
    coords = np.asarray(geom.exterior.coords[:-1] if geom.geom_type == "Polygon" else geom.coords)
    xs, ys = view.pixel(coords[:, 0], coords[:, 1])
    return list(zip(xs.tolist(), ys.tolist()))


def overlay_shapes(view: JobView, df) -> list[tuple]:
    classes = view.pipeline.classes
    colors = dict(zip(classes, colors_for(classes, view.pipeline.colors)))
    out = []
    for r in df.to_dict("records"):
        geom = r["geometry"]
        if geom.geom_type not in ("Point", "Polygon"):
            continue
        color = colors.get(r["label"], render.NOTE)
        kind = "point" if geom.geom_type == "Point" else "polygon"
        out.append((kind, to_pixels(view, geom), color, r["id"]))
    return out


def image(view: JobView, d: Dataset, bands, expression, period, overlay) -> list:
    box = view.box
    if box is None:
        raise ValueError(NO_VIEW)
    same = d is view.data
    exprs = exprs_of(bands, expression) or (view.exprs if same and view.exprs else default_exprs(d))
    if len(exprs) not in (1, 3):
        raise ValueError("bands must be one name (gray) or three (RGB)")
    dates = period if period is not None else (view.dates if same else None)
    west, south, east, north = box.bounds
    wm, hm = east - west, north - south
    w, h = view.size()
    layers, labels = planes(d, box, exprs, dates, w, h)
    pick = to_pixels(view, view.square) if view.square is not None else None
    shown = view.labels() if overlay else None
    shapes = overlay_shapes(view, shown) if shown is not None else []
    stack = np.stack(layers)
    limits = render.limits(stack)
    tiles = []
    for label, p in zip(labels, layers):
        img = render.Image.fromarray(render.to_rgb(p, limits))
        render.paint(img, shapes, pick)
        tiles.append((label, np.asarray(img)))
    view.data, view.exprs, view.dates = d, tuple(exprs), dates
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
    if view.pick is not None:
        px, py = view.pixel(view.pick.lon, view.pick.lat)
        cap.append(f"Your pick (red square) is at x {px:.0f}, y {py:.0f}.")
    if shown is not None:
        n = Counter(r or "note" for r in shown["label"])
        cap.append(f"labels in view: {', '.join(f'{k} {v}' for k, v in n.most_common()) or 'none'}")
    return ["\n".join(cap), Image(data=render.png(render.sheet(tiles)), format="png")]


def listing(view: JobView) -> str:
    df = view.labels()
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


def tool(jv: JobView, datasets: Sequence[Dataset]):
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
        with jv.lock:
            if (lon is None) != (lat is None):
                raise ValueError("give both lon and lat")
            if (x is None) != (y is None):
                raise ValueError("give both x and y, pixels of your view")
            if overlay and list(overlay) != ["labels"]:
                raise ValueError('overlay takes ["labels"]')
            stat = (stat or "").strip() or None
            if dataset == "labels":
                if view is not None:
                    jv.go(view)
                if zoom is not None:
                    jv.zoom(zoom)
                return listing(jv)
            d = by_name.get(dataset) if dataset else jv.data
            if d is None:
                raise ValueError(f"dataset must be one of {[*by_name, 'labels']}")
            if stat and not dated[d.name]:
                raise ValueError(f"{d.name} has no dates; omit stat")
            ll = point(lon, lat) if lon is not None and buffer is None else None
            if x is not None:
                ll = jv.point(x, y)
            if ll is not None:
                what = exprs_of(bands, expression) or tuple(d.bands)
                return table(d, ll, jv.unit_m, jv.crs, what, period, stat)
            if stat:
                raise ValueError("stat collapses a table: give lon and lat, or x and y")
            if jv.images_left == 0:
                raise ToolError("Image budget used up. Finish with the evidence you have.")
            before = jv.box
            try:
                if lon is not None:
                    jv.box = box_at(jv.crs, *point(lon, lat), width(buffer))
                elif view is not None:
                    jv.go(view)
                if zoom is not None:
                    jv.zoom(zoom)
                out = image(jv, d, bands, expression, period, overlay)
            except Exception:
                jv.box = before
                raise
            if jv.images_left is not None:
                jv.images_left -= 1
                out[0] += f"\nImages left: {jv.images_left}."
            return out

    read.__doc__ = describe(datasets, jv.unit_m, dated)
    drop = set() if any(dated.values()) else {"period", "stat"}
    sig = inspect.signature(read)
    params = [p for n, p in sig.parameters.items() if n not in drop]
    setattr(read, "__signature__", sig.replace(parameters=params))
    return read
