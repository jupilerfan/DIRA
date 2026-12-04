# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json

import numpy as np
import pandas as pd
import pytest
from affine import Affine
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely.geometry import Point, box

from dira import Box, Layout, expr
from dira import labels as lab
from dira.core import Pipeline
from dira.job import Job
from dira.layout import fracs, in_bbox, meets, wgs84
from dira.samplers import Pick
from tests.fixtures import documented_dataset
from tests.fixtures.parts import LeastSure, lonlat_of

CRS = "EPSG:32618"
frac = st.floats(0, 1, exclude_max=True)
BANDS = {b: np.random.default_rng(0).uniform(100, 5000, 16).astype(np.float32) for b in "ABC"}


@st.composite
def regions(draw):
    x0 = draw(st.floats(300_000, 700_000))
    y0 = draw(st.floats(1_000_000, 5_000_000))
    w, h = draw(st.floats(100, 50_000)), draw(st.floats(100, 50_000))
    return Box(CRS, (x0, y0, x0 + w, y0 + h))


@given(regions(), frac, frac)
def test_fractions_survive_a_trip_through_lon_and_lat(region, fx, fy):
    gx, gy = fracs(region, *lonlat_of(region, fx, fy))
    assert gx[0] == pytest.approx(fx, abs=1e-6) and gy[0] == pytest.approx(fy, abs=1e-6)


@given(regions(), frac, frac)
def test_a_views_wgs84_box_holds_every_place_in_the_view(view, fx, fy):
    b = wgs84(view)
    for x, y in ((fx, fy), (0, 0), (0, 1), (1, 0), (1, 1), (fx, 0), (0, fy), (fx, 1), (1, fy)):
        assert in_bbox(b, *lonlat_of(view, x, y))


bboxes = st.tuples(*[st.integers(-20, 20)] * 2, *[st.integers(1, 20)] * 2).map(
    lambda t: (t[0], t[1], t[0] + t[2], t[1] + t[3])
)


@given(bboxes, bboxes)
def test_boxes_meet_when_they_share_area(a, b):
    assert meets(a, b) == meets(b, a) == (box(*a).intersection(box(*b)).area > 0)


@st.composite
def layouts(draw):
    p = draw(st.floats(1, 30))
    h, w = draw(st.integers(1, 30)), draw(st.integers(1, 30))
    turn = draw(st.just(0.0) | st.floats(-60, 60))
    t = Affine.translation(500_000, 4_000_000) * Affine.rotation(turn) * Affine.scale(p, -p)
    return Layout(CRS, t, h, w)


@settings(max_examples=50, deadline=None)
@given(layouts(), st.data())
def test_pixels_and_places_round_trip_and_span_covers_the_region(lay, data):
    every = np.arange(lay.height * lay.width)
    assert (lay.pixels(*lay.places(every).T) == every).all()
    xs, ys = lay.transform * (np.array([0, lay.width]), np.array([0, lay.height]))
    x0, x1 = sorted(data.draw(st.floats(min(xs), max(xs))) for _ in range(2))
    y0, y1 = sorted(data.draw(st.floats(min(ys), max(ys))) for _ in range(2))
    region = Box(CRS, (x0, y0, x1 + 1, y1 + 1))
    r0, c0, r1, c1 = lay.span(region)
    rows, cols = np.divmod(every[lay.in_region(region, every)], lay.width)
    assert ((rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)).all()


OPS = {"+": np.add, "-": np.subtract, "*": np.multiply}
bands = st.sampled_from(sorted(BANDS)).map(lambda b: (b, BANDS[b].astype(np.float64)))
numbers = st.floats(-100, 100).map(lambda v: (repr(v), np.full(16, v)))
away = st.floats(1, 100) | st.floats(-100, -1)
divisors = bands | away.map(lambda v: (repr(v), np.full(16, v)))


def combine(children):
    binary = st.tuples(children, st.sampled_from(sorted(OPS)), children).map(
        lambda t: (f"({t[0][0]} {t[1]} {t[2][0]})", OPS[t[1]](t[0][1], t[2][1]))
    )
    ratio = st.tuples(children, divisors).map(
        lambda t: (f"({t[0][0]} / {t[1][0]})", t[0][1] / t[1][1])
    )
    unary = children.map(lambda c: (f"sqrt(abs({c[0]}))", np.sqrt(np.abs(c[1]))))
    return binary | ratio | unary


@settings(max_examples=100)
@given(st.recursive(bands | numbers, combine, max_leaves=6))
def test_formulas_equal_numpy(tree):
    text, want = tree
    with np.errstate(all="ignore"):
        want = want.astype(np.float32)
    assert np.allclose(expr.evaluate(text, BANDS), want, rtol=1e-4, atol=1e-3, equal_nan=True)


def test_a_division_by_near_zero_is_missing():
    assert np.isnan(expr.evaluate("A / (A - A)", BANDS)).all()


@pytest.mark.parametrize(
    "bad", ["A.real", "A[0]", "lambda: A", "max(A, B)", "A // 2", "Z", "__import__('os')"]
)
def test_unsafe_or_unknown_syntax_is_refused(bad):
    with pytest.raises(ValueError):
        expr.evaluate(bad, BANDS)


text = st.none() | st.text(min_size=1)
items = st.fixed_dictionaries(
    {
        "label": st.none() | st.sampled_from(["water", "forest"]),
        "note": text,
        "attributes": st.dictionaries(st.text(), st.integers() | st.text() | st.none()),
        "point": st.tuples(st.floats(-180, 180), st.floats(-90, 90)),
    }
)


@settings(max_examples=50, deadline=None)
@given(st.lists(items, min_size=1, max_size=5))
def test_labels_saved_to_parquet_load_back_unchanged(tmp_path_factory, drawn):
    path = tmp_path_factory.mktemp("labels") / lab.FILE
    rows = pd.DataFrame(
        {
            "id": [f"j0_00/d{i}" for i in range(len(drawn))],
            "geometry": [Point(*d["point"]) for d in drawn],
            "label": [d["label"] for d in drawn],
            "note": [d["note"] for d in drawn],
            "attributes": [json.dumps(d["attributes"]) for d in drawn],
            "job": "j0_00",
            "iteration": 0,
            "made_at": "2026-11-25T00:00:00",
        },
        columns=lab.COLUMNS,
    )
    lab.save(path, rows)
    got = lab.load(path)
    assert got["id"].tolist() == rows["id"].tolist()
    assert got["label"].tolist() == [d["label"] for d in drawn]
    assert got["note"].tolist() == [d["note"] for d in drawn]
    assert [json.loads(s) for s in got["attributes"]] == [d["attributes"] for d in drawn]
    assert all(a.equals_exact(b, 0) for a, b in zip(got["geometry"], rows["geometry"]))


NOISE = documented_dataset()()
before = st.floats(-224, 219)
after = st.floats(229, 672)


@settings(max_examples=50, deadline=None)
@given(regions(), frac, frac, st.floats(1, 30), st.floats(1, 100), before, before, after, after)
def test_a_label_drawn_where_the_view_shows_the_pick_covers_it(
    region, fx, fy, unit, units, left, top, right, bottom
):
    lon, lat = lonlat_of(region, fx, fy)
    pipeline = Pipeline("t", ["a"], [NOISE], samplers=[LeastSure()], unit_m=unit, region=region)
    job = Job(pipeline, Pick(lon, lat, units * unit))
    view = job.current().zoom([left, top, right, bottom])
    x, y = view.pixel(lon, lat)
    assert lab.covers_pick(lab.shape(view, [x, y]), job.square)
    corners = [[x - 1, y - 1], [x + 1, y - 1], [x + 1, y + 1], [x - 1, y + 1]]
    assert lab.covers_pick(lab.shape(view, corners), job.square)
