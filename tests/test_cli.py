# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`dira demo` and `dira inspect` from the command line."""

import json

from click.testing import CliRunner

from dira.cli import main


def test_demo_and_inspect(tmp_path):
    r = CliRunner().invoke(main, ["demo", "--out", str(tmp_path / "d"), "--size", "256"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "d" / "demo.tif").exists()
    assert (tmp_path / "d" / "dira" / "pipeline.py").exists()
    assert (tmp_path / "d" / "dira" / "config.toml").exists()
    r = CliRunner().invoke(main, ["inspect", str(tmp_path / "d" / "demo.tif")])
    assert r.exit_code == 0, r.output
    facts = json.loads(r.output)
    assert facts["width"] == 256 and facts["suggest"]["side"] == 256 and "tiled" in facts


def test_setup_takes_the_cell_size(tmp_path):
    r = CliRunner().invoke(main, ["demo", "--out", str(tmp_path / "d"), "--size", "256"])
    assert r.exit_code == 0, r.output
    home = tmp_path / "home"
    r = CliRunner().invoke(
        main,
        ["setup", "--home", str(home), "--image", str(tmp_path / "d" / "demo.tif"),
         "--classes", "a,b", "--unit-m", "8", "--cell-m", "64", "--brief", "infer"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "cell_m = 64.0" in (home / "config.toml").read_text()


def test_smoke_refuses_a_directory_it_did_not_create(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    r = CliRunner().invoke(main, ["smoke", "--runner", "copilot", "--out", str(out)])
    assert r.exit_code != 0 and "is not empty" in r.output
    assert (out / "keep.txt").read_text() == "mine"
