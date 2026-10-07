# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The labelers' quadtree: paths, center units, region reads, the rendered view, the pin."""

from types import SimpleNamespace

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from dira import quadtree, spatial
from dira.memory import Memory
from dira.quadtree import box, center_unit, depth, join, parse
from tests.fixtures import at_site, is_red, png_array


def test_depth_and_path_math():
    assert [depth(s) for s in (64, 40, 704, 1000, 8)] == [3, 2, 6, 7, 1]
    assert box("") == (0, 0, 1, 1) and box("2") == (0.5, 0, 1, 0.5) and box("3") == (0, 0.5, 0.5, 1)
    assert box("2/4/1") == (0.75, 0.25, 0.875, 0.375)
    assert parse(" 2 / 4 ") == (2, 4) and join((2, 4, 1)) == "2/4/1" and parse("") == ()
    for bad in ("5", "2/x", "0"):
        with pytest.raises(ValueError):
            parse(bad)


def test_center_unit_on_the_synthetic_lattice(synthetic_project):
    pipeline = synthetic_project.pipeline
    ds = pipeline.dataset
    assert center_unit(ds, "") == 32 * 64 + 32
    assert center_unit(ds, "1/1/1") == 4 * 64 + 4 == 260
    assert center_unit(ds, "4/4/4") == 60 * 64 + 60
    assert center_unit(ds, "2/2/2") == 4 * 64 + 60


def test_census_and_path_of_unit(synthetic_project):
    ds = synthetic_project.pipeline.dataset
    assert (
        quadtree.path_of_unit(ds, 260, 3) == "1/1/1"
        and quadtree.path_of_unit(ds, 60 * 64 + 60, 2) == "4/4"
    )
    lines = quadtree.census(
        ds, np.array([260, 261, 60 * 64 + 60]), np.array([0, 0, 2]), ["a", "b", "c"]
    )
    assert lines[0] == "1/1: 2 labels (a 2)" and lines[1] == "4/4: 1 labels (c 1)"
    assert lines[2] == "14 of the 16 views hold no label yet"


def _explorer(p, job="j0_00", text="find water"):
    m = Memory(p.root)
    gid = m.add("explore", "", "judge", p.iteration, text, meta={"view": None})
    m.pick([gid], job)
    return gid, m, spatial.Explorer(p, p.pipeline, m, job)


def test_view_renders_grid_mark_and_caption(synthetic_project):
    p = synthetic_project
    ex = spatial.Explorer(p, p.pipeline, Memory(p.root), "j0_00")
    with pytest.raises(ToolError, match="claim an `explore` task"):
        ex.view()
    gid, m, ex = _explorer(p)
    cap, img = ex.view()
    assert cap.startswith('zoom 0 of 3, path "whole", 640 m across, true color, no map yet; ')
    assert "labels inside this view: none" in cap and "`claim_task` with x and y" in cap
    a = png_array(img.data)
    assert a.shape == (448, 448, 3)
    yellow = (a == np.array(spatial.GRID)).all(-1)
    assert yellow[:, 222:227].any(1).mean() > 0.8 and yellow[222:227, :].any(0).mean() > 0.8
    assert is_red(a).sum() > 20
    cap, img = ex.view("1/1/1")
    assert "zoom 3 of 3" in cap and ex.path == "1/1/1" and ex.views == 2
    assert is_red(png_array(img.data)).sum() > 100  # the unit outline
    cap, _ = ex.view(bands=["r"])
    assert "grayscale = r" in cap
    with pytest.raises(ToolError, match="zoom 3 is the last"):
        ex.view("1/1/1/1")
    with pytest.raises(ToolError, match="quadrant digits"):
        ex.view("7")
    doc = ex.doc()
    assert doc.startswith("path: a view of the mapped region") and "12 views" in doc
    assert set(ex.tools(lambda u: None)) == set(spatial.TOOLS) == {"review_mistake"}


def test_view_with_a_map_and_the_pin(synthetic_project):
    p = synthetic_project
    pipeline = p.pipeline
    rng = np.random.default_rng(0)
    it = p.it_dir(0)
    np.save(it / "map_class.npy", rng.integers(0, 4, pipeline.n_units).astype(np.int16))
    np.save(it / "uncertainty.npy", rng.random(pipeline.n_units).astype(np.float32))
    p.meta["iteration"] = 1
    gid, m, ex = _explorer(p, "j1_00", "water")
    cap, img = ex.view()
    a = png_array(img.data)
    assert a.shape[0] > 448 and a.shape[1] > 900 and "no map yet" not in cap  # imagery + map
    rec = m.state()[gid]
    sid = m.add("seed", "1/1/1", "system", 1, unit=5, meta={"tile": "r0c0"})
    seed = m.state()[sid]
    with pytest.raises(ToolError, match="x and y pin an explore task"):
        ex.locate(seed, 50.0, 50.0)
    with pytest.raises(ToolError, match="both x and y"):
        ex.locate(rec, 50.0, None)
    with pytest.raises(ToolError, match="both x and y"):
        ex.locate(rec, 120.0, 50.0)
    g = quadtree.unit_grid(pipeline.dataset, "")
    spot = int(g[int(0.25 * g.shape[0]), int(0.75 * g.shape[1])])
    located = ex.locate(rec, 75.0, 25.0)  # zoom 0: a spot by percentages resolves to one unit
    assert (
        located.unit == spot and located.meta["x"] == 75.0 and located.meta["found_by"] == "j1_00"
    )
    assert located.meta["predicted"] in pipeline.classes and 0 <= located.meta["uncertainty"] <= 1
    assert located.path == quadtree.path_of_unit(pipeline.dataset, spot, 3)
    gid2, _, ex2 = _explorer(p, "j1_01")
    ex2.view()  # the whole region again: that spot is taken now
    with pytest.raises(ToolError, match="already has task"):
        ex2.locate(m.state()[gid2], 75.0, 25.0)
    with pytest.raises(ToolError, match="already sits"):
        ex.locate(m.state()[gid], 10.0, 10.0)
    ex2.view("1/1")
    inner = ex2.locate(m.state()[gid2], 50.0, 50.0)
    assert inner.unit in quadtree.unit_grid(pipeline.dataset, "1/1")
    assert m.state()[gid2].unit == inner.unit


def test_pin_without_a_view_uses_the_whole_region(synthetic_project):
    p = synthetic_project
    gid, m, ex = _explorer(p)
    rec = ex.locate(m.state()[gid], 0.0, 0.0)
    assert rec.unit == 0 and ex.path is None
    gid2, _, ex2 = _explorer(p, "j0_01")
    with pytest.raises(ToolError, match="already has task"):
        ex2.locate(m.state()[gid2], 0.0, 0.0)


def test_map_window_aligns_with_the_unit_and_read_shows_it(synthetic_project):
    from dira import read

    p = synthetic_project
    ds = p.pipeline.dataset
    side = ds.side
    m = (np.arange(side * side) % 4).astype(np.int16)  # class = column mod 4
    unit = 10 * side + 20
    cls = spatial.map_window(ds, m, unit, 7 * ds.unit_m, 448)
    assert cls.shape == (448, 448) and cls[224, 224] == m[unit]
    assert cls[224, 0] == m[unit - 3] and cls[224, 447] == m[unit + 3]  # 3 units either side
    edge = spatial.map_window(ds, m, 0, 7 * ds.unit_m, 448)
    assert (edge[:190, :] == -1).all() and edge[224, 224] == m[0]  # beyond the grid
    pal = np.zeros((4, 3), np.uint8)
    pal[:, 0] = 255
    ex = SimpleNamespace(
        beside=lambda u, w: (cls, list("abcd"), pal), view=None, doc=lambda **_: ""
    )
    tool = at_site(read.tools(p.pipeline.datasets, unit, ex)["read"], ds, unit)
    cap, img = tool(buffer=3 * ds.unit_m)
    a = png_array(img.data)
    assert a.shape[1] > 900 and "map of the same window" in cap  # imagery beside the map
    plain = at_site(read.tools(p.pipeline.datasets, unit)["read"], ds, unit)(buffer=3 * ds.unit_m)[
        1
    ]
    assert png_array(plain.data).shape[1] == 448


def test_read_has_no_path_without_a_view(synthetic_project):
    import inspect

    from dira import read

    p = synthetic_project
    plain = read.tools(p.pipeline.datasets, 2000)["read"]
    assert "path" not in inspect.signature(plain).parameters and "path:" not in str(plain.__doc__)
    seen = []
    ex = SimpleNamespace(
        beside=None, view=lambda *a: seen.append(a) or ["cap"], doc=lambda **_: "path: x"
    )
    with_view = read.tools(p.pipeline.datasets, 2000, ex)["read"]
    assert "path" in inspect.signature(with_view).parameters and "path: x" in str(with_view.__doc__)
    assert with_view(path="2", bands=["r"]) == ["cap"] and seen == [("2", ["r"], None, None)]
