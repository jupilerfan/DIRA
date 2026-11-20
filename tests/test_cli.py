# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`dira inspect` and `dira setup` from the command line."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Lock
from time import sleep

import numpy as np
import pytest
import rasterio
from click.testing import CliRunner
from scipy.io import netcdf_file

from dira import IO_LOCK
from dira.cli import main
from tests.fixtures import rasters


def test_inspect_lists_files_folders_and_patterns(world):
    r = CliRunner().invoke(
        main, ["inspect", str(world), str(world.parent), str(world.parent / "*.tif")]
    )
    assert r.exit_code == 0, r.output
    facts = json.loads(r.output)
    assert facts["n_files"] == 3 and facts["not_found"] == []
    f = facts["files"][0]
    assert (f["width"], f["count"], f["descriptions"]) == (256, 3, ["r", "g", "b"])
    assert f["res_m"] == 2.5 and f["crs"] == "EPSG:32618" and len(facts["bounds_wgs84"]) == 4


def test_inspect_reads_a_zarr_store_as_one_image_with_its_dimensions(tmp_path):
    store = rasters.cube(tmp_path / "imagery" / "cube.zarr")
    inside = [
        str(p) for p in (tmp_path / "*" / "*" / "*", store / "*", store / "data" / "c" / "**")
    ]
    paths = [
        str(store),
        str(store.parent),
        str(store.parent / "*.zarr"),
        str(tmp_path / "**" / "*"),
    ]
    r = CliRunner().invoke(main, ["inspect", *paths, *inside])
    assert r.exit_code == 0, r.output
    facts = json.loads(r.stdout)
    assert facts["n_files"] == 4 and facts["not_found"] == inside and facts["unreadable"] == []
    f = facts["files"][0]
    assert (f["width"], f["height"], f["count"], f["res_m"]) == (5, 4, 6, 10)
    assert f["crs"] == "EPSG:32618" and f["size_mb"] is None
    assert f["dims"] == {
        "time": {"values": ["19723", "19737"], "unit": "days since 1970-01-01"},
        "band": {"values": ["0", "1", "2"], "unit": None},
    }


@pytest.mark.parametrize("n_times", [12, 13])
def test_inspect_previews_only_long_zarr_dimensions(tmp_path, n_times):
    store = rasters.cube(tmp_path / "cube.zarr", n_times=n_times)
    r = CliRunner().invoke(main, ["inspect", str(store)])
    assert r.exit_code == 0, r.output
    dim = json.loads(r.stdout)["files"][0]["dims"]["time"]
    dates = [str(19723 + 14 * i) for i in range(n_times)]
    expected = (
        {"values": dates}
        if n_times == 12
        else {"count": 13, "first": dates[:3], "last": dates[-3:]}
    )
    assert dim == {**expected, "unit": "days since 1970-01-01"}


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")  # a group has none
def test_inspect_describes_each_array_of_a_zarr_group(tmp_path):
    x, y = 400005.0 + 10.0 * np.arange(5), 4299995.0 - 10.0 * np.arange(4)
    plane = np.ones((4, 5), np.uint16)
    store = rasters.zarr(tmp_path / "bands.zarr", {
        "red": (("y", "x"), plane, {}), "nir": (("y", "x"), plane, {}),
        "y": (("y",), y, {}), "x": (("x",), x, {}),
    })  # fmt: skip
    odd = rasters.zarr(tmp_path / "odd.zarr", {"red": (("y", "x"), plane, {})})
    meta = json.loads((odd / "red" / "zarr.json").read_text())
    (odd / "red" / "zarr.json").write_text(json.dumps(meta | {"codecs": [{"name": "unknown"}]}))
    facts = json.loads(CliRunner().invoke(main, ["inspect", str(store), str(odd)]).stdout)
    group, *arrays = facts["files"]
    assert group["subdatasets"] == [f'ZARR:"{store}":/nir', f'ZARR:"{store}":/red']
    assert [a["path"] for a in arrays] == group["subdatasets"]
    assert {a["crs"] for a in arrays} == {"EPSG:32618"} and len(facts["bounds_wgs84"]) == 4
    [unreadable] = facts["unreadable"]
    assert unreadable.startswith(f"{odd}: ") and unreadable.endswith("finds no array it can read")


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")  # no geotransform
def test_inspect_serializes_netcdf_files_and_variables_and_previews_long_axes(
    tmp_path, monkeypatch
):
    dates = np.arange(64) * 14 + 19723  # too long for the 200-character tag summary
    paths = [tmp_path / "first.nc", tmp_path / "second.nc"]
    for path in paths:
        with netcdf_file(path, "w") as ds:
            for name, length in (("t", len(dates)), ("level", 2), ("y", 3), ("x", 4)):
                ds.createDimension(name, length)
            time = ds.createVariable("t", "i", ("t",))
            time[:] = dates
            time.units = "days since 1970-01-01"
            for name in ("red", "nir"):
                ds.createVariable(name, "h", ("t", "level", "y", "x"))[:] = 1

    # Detect overlapping opens before they can crash GDAL. Still read the actual files.
    opening = Lock()
    real_open = rasterio.open

    def dataset_can_read():
        if not IO_LOCK.acquire(blocking=False):
            return False
        IO_LOCK.release()
        return True

    @contextmanager
    def checked_open(path):
        assert opening.acquire(blocking=False), f"concurrent netCDF open: {path}"
        try:
            assert not dataset_worker.submit(dataset_can_read).result(timeout=2)
            sleep(0.02)  # give another worker time to enter, even on a fast local disk
            with real_open(path) as src:
                yield src
        finally:
            opening.release()

    monkeypatch.setattr(rasterio, "open", checked_open)
    with ThreadPoolExecutor(1) as dataset_worker:
        r = CliRunner().invoke(main, ["inspect", *map(str, paths)])
    assert r.exit_code == 0, r.output
    facts = json.loads(r.stdout)
    assert facts["n_files"] == 2 and facts["unreadable"] == []
    first, second, *arrays = facts["files"]
    assert [a["path"] for a in arrays] == first["subdatasets"] + second["subdatasets"]
    assert [a["path"].rsplit(":", 1)[-1] for a in arrays] == ["nir", "red", "nir", "red"]
    for a in arrays:
        assert (a["width"], a["height"], a["count"]) == (4, 3, 2 * len(dates))
        assert a["dims"] == {
            "t": {
                "count": len(dates),
                "first": list(map(str, dates[:3])),
                "last": list(map(str, dates[-3:])),
                "unit": "days since 1970-01-01",
            },
            "level": {"values": ["1", "2"], "unit": None},
        }


def test_setup_saves_the_settings_scripts_pass(tmp_path, world):
    home = tmp_path / "home"
    r = CliRunner().invoke(
        main,
        ["setup", "--home", str(home), "--image", str(world), "--classes", "a,b",
         "--unit-m", "8", "--description", "a world",
         "--colors", "#000000,#ffffff", "--labeler-capabilities", "", "--sampler-capabilities", ""],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["next"].startswith("write dira/pipeline.py")
    text = (home / "config.toml").read_text()
    assert "unit_m = 8.0" in text and 'description = "a world"' in text
    assert 'colors = ["#000000", "#ffffff"]' in text and "imagery = [" in text
    assert text.count("capabilities = []") == 2


def test_a_refused_setup_saves_nothing(tmp_path, world):
    home = tmp_path / "home"
    ok = ["setup", "--home", str(home), "--image", str(world), "--classes", "a,b"]
    assert CliRunner().invoke(main, ok).exit_code == 0
    before = (home / "config.toml").read_text()
    for bad in (["--labelers", "0"], ["--effort", "banana"], ["--classes", "a,A"],
                ["--unit-m", "0"], ["--labeler-capabilities", "web,browse"]):  # fmt: skip
        r = CliRunner().invoke(main, [*ok[:3], *bad, "--brief-text", "x"])
        assert r.exit_code != 0 and "nothing saved" in str(r.exception), bad
    assert (home / "config.toml").read_text() == before and not (home / "BRIEF.md").exists()
