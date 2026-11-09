# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A Dataset with a time axis gets the `read` tool's per-date tables, statistics over time and
images of chosen dates."""

import copy
import inspect

import pytest

from dira import check, read
from tests.fixtures import at_site, rasters
from tests.fixtures.parts import World


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    return World(rasters.stack(tmp_path_factory.mktemp("stack") / "st.tif"))


def _site(ds) -> tuple[float, float]:
    """The centre of the stack, imaged on every date."""
    from dira.quadtree import lonlat_of

    return lonlat_of(ds, 0.5, 0.5)


def test_read_tool_serves_the_series(stack):
    ds = stack
    tool = read.tools([ds], _site(ds))["read"]
    assert {"period", "stat"} <= set(inspect.signature(tool).parameters)
    read_ = at_site(tool, *_site(ds))
    lines = read_().splitlines()
    assert len(lines) == 4 and lines[0].split()[0] == "date" and "valid" not in lines[0]
    assert lines[2].split()[0] == "2024-06-15"
    mean = read_(stat="mean").splitlines()
    assert len(mean) == 4 and mean[0].startswith("mean of b0 over 2024-06-01 to 2024-07-01 =")
    peak = read_(stat="peak", expression="b1 - b0", period=["2024-06-10/2024-07-31"])
    assert peak.startswith("peak of b1 - b0 over 2024-06-15 to 2024-07-01 = 2024-")
    both = read_(buffer=4 * ds.unit_m, period=["2024-06-01", "2024-06-15"])
    assert "dates left to right" in both[0] and "2024-06-01, 2024-06-15." in both[0]
    every = read_(buffer=4 * ds.unit_m)  # without period, every date
    assert "2024-06-01, 2024-06-15, 2024-07-01." in every[0]
    doc = tool.__doc__ or ""
    assert "Dates, one image each: 2024-06-01, 2024-06-15, 2024-07-01." in doc
    for bad in (["2025-01-01"], [2], ["June"]):  # no image then; no step numbers; not a date
        with pytest.raises(ValueError):
            read_(period=bad)


def test_check_reads_one_date_of_a_series(stack):
    ll = _site(stack)
    check._declared(stack, ll, (stack.unit_m,))
    every = copy.copy(stack)  # a read that ignores `time_indices` returns every date
    every.read = lambda lon, lat, w, bands=None, time_indices=None, px=None: World.read(
        stack, lon, lat, w, bands, None, px
    )
    t = len(stack.time_labels)
    with pytest.raises(ValueError, match=rf"time_indices=\[{t - 1}\]\) -> \({t}, 1,"):
        check._declared(every, ll, (stack.unit_m,))


def test_check_refuses_a_series_without_time_labels(stack):
    stale = copy.copy(stack)  # a dataset that still names its dates `times`
    stale.times, stale.time_labels = stack.time_labels, None
    t = len(stack.time_labels)
    with pytest.raises(ValueError, match=rf"returns {t} time steps, but its time_labels list none"):
        check._declared(stale, _site(stack), (stack.unit_m,))
