# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The labelers' quadtree: paths, center units, region reads, the rendered view, the pin."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from dira import quadtree, read, spatial
from dira.memory import Memory
from dira.quadtree import box, depth, join, parse
from tests.fixtures import is_red, png_array


def test_depth_and_path_math():
    assert [depth(s) for s in (64, 40, 704, 1000, 8)] == [3, 2, 6, 7, 1]
    assert box("") == (0, 0, 1, 1) and box("2") == (0.5, 0, 1, 0.5) and box("3") == (0, 0.5, 0.5, 1)
    assert box("2/4/1") == (0.75, 0.25, 0.875, 0.375)
    assert parse(" 2 / 4 ") == (2, 4) and join((2, 4, 1)) == "2/4/1" and parse("") == ()
    for bad in ("5", "2/x", "0"):
        with pytest.raises(ValueError):
            parse(bad)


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


def test_view_doc_offers_period_when_a_later_dataset_has_dates(synthetic_project):
    p = synthetic_project
    ex = spatial.Explorer(p, p.pipeline, Memory(p.root), "j0_00")
    stack = copy.copy(p.pipeline.dataset)
    stack.name, stack.times = "stack", ("2024-06-01",)
    doc = read.tools([p.pipeline.dataset, stack], None, ex)["read"].__doc__ or ""
    assert "bands, expression and period apply" in doc


def test_read_tool_with_views_does_not_read_imagery(synthetic_project, monkeypatch):
    p = synthetic_project
    ds = p.pipeline.dataset
    ds.__dict__.pop("valid", None)
    calls = []
    original = ds.read

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(ds, "read", counted)
    ex = spatial.Explorer(p, p.pipeline, Memory(p.root), "j0_00")
    read.tools(p.pipeline.datasets, None, ex)
    assert not calls


def _explorer(p, job="j0_00", text="find water"):
    m = Memory(p.root)
    gid = m.add("label", "", "Asker", p.iteration, meta={"hint": text})
    m.claim(gid, job)
    return gid, m, spatial.Explorer(p, p.pipeline, m, job)


def test_view_renders_grid_mark_and_caption(synthetic_project):
    p = synthetic_project
    ex = spatial.Explorer(p, p.pipeline, Memory(p.root), "j0_00")
    with pytest.raises(ToolError, match="you hold no task"):
        ex.view()
    gid, m, ex = _explorer(p)
    cap, img = ex.view()
    assert cap.startswith('zoom 0 of 3, path "whole", 640 m across, true color; ')
    assert "your site is not in it" in cap and "labels inside this view: none" in cap
    assert "with this path and x and y" in cap
    a = png_array(img.data)
    assert a.shape == (448, 448, 3)
    yellow = (a == np.array(spatial.GRID)).all(-1)
    assert yellow[:, 222:227].any(1).mean() > 0.8 and yellow[222:227, :].any(0).mean() > 0.8
    assert is_red(a).sum() == 0  # a region task has no site yet: nothing outlined
    cap, img = ex.view("1/1/1")
    assert "zoom 3 of 3" in cap and ex.path == "1/1/1" and ex.views == 2
    cap, _ = ex.view(bands=["r"])
    assert "grayscale = r" in cap
    with pytest.raises(ToolError, match="zoom 3 is the last"):
        ex.view("1/1/1/1")
    with pytest.raises(ToolError, match="quadrant digits"):
        ex.view("7")
    doc = ex.doc(False)
    assert doc.startswith("path: a view of the region") and "12 views" in doc
    assert "drop digits to zoom out" in doc and "x and y" in doc
    lid = m.add("label", "1/1/1", "system", 0, unit=260)
    lab = spatial.Explorer(p, p.pipeline, m, "j0_01")
    m.claim(lid, "j0_01")
    cap, img = lab.view("1/1/1")
    assert "your site outlined in red" in cap and is_red(png_array(img.data)).sum() > 100
    cap, img = lab.view("4")
    assert "your site is not in it" in cap and is_red(png_array(img.data)).sum() == 0
    other = copy.copy(p.pipeline.dataset)
    other.name = "lastyear"
    cap, _ = lab.view("1/1/1", other)
    assert cap.startswith('zoom 3 of 3, path "1/1/1", lastyear, 80 m across')


def test_captions_count_notes_only_for_a_run_with_memory(synthetic_project):
    p = synthetic_project
    _, m, ex = _explorer(p)
    m.add("note", "", "j0_09", 0, "water is dark")
    assert "1 notes at this path or above" in ex.view()[0] and "notes" in ex.doc(False)
    p.k["labeler_capabilities"] = ["web", "notes"]
    _, _, ex = _explorer(p, job="j0_01")
    assert "notes" not in ex.view()[0] and "notes" not in ex.doc(False)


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
    assert png_array(img.data).shape == (448, 448, 3)  # imagery only: no view shows the map
    rec = m.state()[gid]
    sid = m.add("label", "1/1/1", "system", 1, unit=5, meta={"tile": "r0c0"})
    seed = m.state()[sid]
    with pytest.raises(ToolError, match="already sits at unit 5"):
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
    assert "predicted" not in located.meta and "uncertainty" not in located.meta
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


def test_pin_without_a_view_uses_the_tasks_view(synthetic_project):
    p = synthetic_project
    gid, m, ex = _explorer(p)
    rec = ex.locate(m.state()[gid], 0.0, 0.0)
    assert rec.unit == 0 and ex.path is None
    gid2, _, ex2 = _explorer(p, "j0_01")
    with pytest.raises(ToolError, match="already has task"):
        ex2.locate(m.state()[gid2], 0.0, 0.0)
    m2 = Memory(p.root)
    g3 = m2.add("label", "4", "Asker", p.iteration, meta={"hint": "find roofs"})
    m2.claim(g3, "j0_02")
    ex3 = spatial.Explorer(p, p.pipeline, m2, "j0_02")
    ex3.view("1")  # a view outside the task's region: no pin there
    with pytest.raises(ToolError, match='outside your task.s region "4"'):
        ex3.locate(m2.state()[g3], 50.0, 50.0)
    ex3.view("4")
    assert ex3.locate(m2.state()[g3], 0.0, 0.0).unit == 32 * 64 + 32  # quadrant 4's top-left


def test_spot_lonlat_and_unit_agree(synthetic_project):
    ds = synthetic_project.pipeline.dataset
    assert quadtree.spot("2/4", 0, 100) == (0.75, 0.5)
    assert quadtree.unit_at(ds, "", 0, 0) == 0 and quadtree.unit_at(ds, "", 100, 100) == 64 * 64 - 1
    assert quadtree.unit_at(ds, "1/1/1", 50.0, 50.0) == 4 * 64 + 4 == 260
    lon, lat = quadtree.lonlat_at(ds, "1/1/1", 56.25, 56.25)  # the centre of unit 260
    assert np.allclose((lon, lat), ds.center(260))
    with pytest.raises(ValueError, match="percent"):
        quadtree.spot("", 101, 5)


def test_read_has_no_path_without_a_view(synthetic_project):
    import inspect

    from dira import read

    p = synthetic_project
    ds = p.pipeline.dataset
    plain = read.tools(p.pipeline.datasets, 2000)["read"]
    assert not {"path", "x", "y"} & set(inspect.signature(plain).parameters)
    assert "path:" not in str(plain.__doc__)
    seen = []
    ex = SimpleNamespace(
        view=lambda *a: seen.append(a) or ["cap"],
        doc=lambda *_: "path: x",
        lonlat=lambda path, x, y: quadtree.lonlat_at(ds, path, x, y),
    )
    with_view = read.tools(p.pipeline.datasets, 2000, ex)["read"]
    params = inspect.signature(with_view).parameters
    assert {"path", "x", "y"} <= set(params) and "path: x" in str(with_view.__doc__)
    assert with_view(path="2", bands=["r"]) == ["cap"] and seen == [("2", ds, ["r"], None, None)]
    lon, lat = ds.center(2000)
    x, y = (2000 % 64 + 0.5) / 64 * 100, (2000 // 64 + 0.5) / 64 * 100
    spot = with_view(path="", x=x, y=y)  # the site's own centre, read by percent
    assert spot.startswith(f'x {x:g}, y {y:g} of view "" is lon ')
    assert spot.split("\n", 1)[1] == with_view(lon=lon, lat=lat)
    for bad, msg in (
        ({}, "give a place, lon and lat, or a path"),
        ({"x": 5.0, "y": 5.0}, "give its path"),
        ({"path": "2", "x": 5.0}, "both x and y"),
        ({"path": "2", "lon": lon, "lat": lat}, "give one place"),
    ):
        with pytest.raises(ValueError, match=msg):
            with_view(**bad)
