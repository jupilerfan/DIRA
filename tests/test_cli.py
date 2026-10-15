# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`dira inspect` and `dira setup` from the command line."""

import json

from click.testing import CliRunner

from dira.cli import main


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


def test_setup_saves_the_settings_scripts_pass(tmp_path, world):
    home = tmp_path / "home"
    r = CliRunner().invoke(
        main,
        ["setup", "--home", str(home), "--image", str(world), "--classes", "a,b",
         "--unit-m", "8", "--tile-m", "64", "--brief", "infer", "--description", "a world",
         "--colors", "#000000,#ffffff", "--iters-per-epoch", "2"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["next"].startswith("write dira/pipeline.py")
    text = (home / "config.toml").read_text()
    assert "tile_m = 64.0" in text and 'description = "a world"' in text
    assert "iters_per_epoch = 2" in text and "imagery = [" in text
