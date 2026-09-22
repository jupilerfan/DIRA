# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import numpy as np
import pytest

from dira import expr as ex

BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]


def _bands(n=16, seed=0):
    rng = np.random.default_rng(seed)
    return {b: rng.uniform(100, 5000, size=n).astype(np.float32) for b in BANDS}


def test_formulas_match_numpy():
    d = _bands()
    ndvi = ex.evaluate("(B08 - B04) / (B08 + B04)", d)
    assert np.allclose(ndvi, (d["B08"] - d["B04"]) / (d["B08"] + d["B04"]), atol=1e-5)
    evi = ex.evaluate("2.5 * (B08 - B04) / (B08 + 6 * B04 - 7.5 * B02 + 1e4)", d)
    ref = 2.5 * (d["B08"] - d["B04"]) / (d["B08"] + 6 * d["B04"] - 7.5 * d["B02"] + 1e4)
    assert np.allclose(evi, ref, atol=1e-5)
    reip = ex.evaluate("700 + 40 * ((B04 + B07) / 2 - B05) / (B07 - B05)", d)
    ref = 700 + 40 * ((d["B04"] + d["B07"]) / 2 - d["B05"]) / (d["B07"] - d["B05"])
    assert np.allclose(reip, ref, rtol=1e-5)
    assert np.allclose(ex.evaluate("sqrt(abs(-B03))", d), np.sqrt(d["B03"]), rtol=1e-6)
    assert ex.evaluate("B08", d).shape == (16,) and ex.evaluate("2", d).shape == (16,)


def test_division_by_zero_and_nan_propagate():
    d = _bands()
    d["B04"] = d["B08"].copy()
    d["B04"][3] = np.nan
    out = ex.evaluate("(B08 - B04) / (B08 - B04)", d)
    assert np.isnan(out).all()  # 0/0 everywhere, NaN at 3


@pytest.mark.parametrize(
    "bad",
    [
        "__import__('os')",
        "B08.real",
        "B08[0]",
        "lambda: 1",
        "NDVI",
        "max(B08, B04)",
        "B08 // B04",
        "B08 if B04 else B03",
        "(B08 +",
    ],
)
def test_rejects_unsafe_or_unknown(bad):
    with pytest.raises(ValueError):
        ex.evaluate(bad, _bands())


def test_collapse_stats():
    x = np.array([1.0, np.nan, 5.0, 3.0])
    got = {s: float(ex.collapse(x, s)) for s in ex.STATS}
    assert got["mean"] == 3 and got["median"] == 3 and got["min"] == 1 and got["max"] == 5
    assert got["range"] == 4 and np.isclose(got["std"], np.std([1, 5, 3]))
    assert got["peak"] == 3 and got["trough"] == 1  # 1-indexed positions
    assert np.isnan(ex.collapse(np.full(4, np.nan), "peak"))
    with pytest.raises(ValueError):
        ex.collapse(x, "argmax")


def test_fmt_value_and_series_table():
    assert ex.fmt_value("B08", 1234.6) == "1235"
    assert ex.fmt_value("VH", -15.26) == "-15.3"
    assert ex.fmt_value("ndvi", 0.4567) == "0.457" and ex.fmt_value("B08", np.nan) == "-"
    assert ex.fmt_value("b04", 0.0342) == "0.034" and ex.fmt_value("x", 1.234) == "1.23"
    assert ex.fmt_value("x", 12.345) == "12.3" and ex.fmt_value("x", 1234.5) == "1234"
    assert ex.fmt_value("ndvi", 7.0, stat="peak") == "7"
    values = {"B08": np.array([1000.0, np.nan]), "VH": np.array([-15.26, -14.0])}
    steps = [(1, "2023-01-01/2023-01-15"), (2, "2023-01-16/2023-01-31")]
    fmt = ex.fmt_value
    extra = {"n_px": [9, 0], "scenes": [3, 0], "valid": [1.0, float("nan")]}
    lines = ex.series_table(values, steps, fmt, extra).splitlines()
    assert lines[0].split() == ["t", "time", "B08", "VH", "n_px", "scenes", "valid"]
    assert lines[1].split() == ["1", "2023-01-01/2023-01-15", "1000", "-15.3", "9", "3", "1.00"]
    assert lines[2].split() == ["2", "2023-01-16/2023-01-31", "-", "-14.0", "0", "0", "-"]
    static = ex.series_table({"r": np.array([39.0])}, None, fmt, {"n_px": [1]}).splitlines()
    assert static[0].split() == ["r", "n_px"] and static[1].split() == ["39.0", "1"]
