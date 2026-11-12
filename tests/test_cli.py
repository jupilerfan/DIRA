# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`dira inspect` and `dira setup` from the command line."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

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
    inside = str(tmp_path / "*" / "*" / "*")  # only reaches into the store
    paths = [
        str(store),
        str(store.parent),
        str(store.parent / "*.zarr"),
        str(tmp_path / "**" / "*"),
    ]
    r = CliRunner().invoke(main, ["inspect", *paths, inside])
    assert r.exit_code == 0, r.output
    facts = json.loads(r.stdout)
    assert facts["n_files"] == 4 and facts["not_found"] == [inside] and facts["unreadable"] == []
    f = facts["files"][0]
    assert (f["width"], f["height"], f["count"], f["res_m"]) == (5, 4, 6, 10)
    assert f["crs"] == "EPSG:32618" and f["size_mb"] is None
    assert f["dims"] == {
        "time": {"values": ["19723", "19737"], "unit": "days since 1970-01-01"},
        "band": {"values": ["0", "1", "2"], "unit": None},
    }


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
