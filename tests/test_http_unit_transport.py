# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Claude and Codex labelers reach the run's one in-process HTTP unit server, named by a
per-job header, instead of each spawning a stdio unit server."""

import json

import pytest

from dira import config, loop
from dira.agents import unit_http
from dira.project import Project
from tests.conftest import make_project_dir
from tests.fixtures.fake_cli import install


@pytest.mark.parametrize("runner", ["claude", "codex"])
def test_cli_labelers_share_the_http_unit_server(tmp_path, world, monkeypatch, runner):
    install(tmp_path, monkeypatch.setenv, runner)
    cfg = make_project_dir(tmp_path / "dira", world, labelers=4)
    config.save(
        cfg.project_dir, advanced={"transport": "cli", "workers": 4}, runner={"name": runner}
    )
    cfg = config.load(cfg.project_dir)  # the runner is frozen into the run at create time
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)

    out = loop.label(p)
    assert out["labeled"] + out["abstained"] == out["n"] and out["failed"] == 0

    run_dirs = sorted((p.it_dir(0) / "runs" / "label").glob("j*"))
    for d in run_dirs:
        argv = json.loads((d / "argv.json").read_text())
        assert "dira.agents.unit_server" not in argv  # no stdio server subprocess
        assert (d / "tools.jsonl").read_text().strip()  # the in-process server logged its calls
        if runner == "claude":
            spec = json.loads((d / "mcp.json").read_text())["mcpServers"]["unit"]
            assert spec["type"] == "http" and spec["headers"][unit_http.HEADER]
        else:
            assert any(a.startswith("mcp_servers.unit.url=") for a in argv)
            assert any("mcp_servers.unit.http_headers=" in a for a in argv)

    tokens = set()
    for d in run_dirs:
        argv = json.loads((d / "argv.json").read_text())
        blob = (
            " ".join(argv) + (d / "mcp.json").read_text()
            if (d / "mcp.json").exists()
            else " ".join(argv)
        )
        tokens.add(unit_http.HEADER in blob)
    assert tokens == {True}  # every job carried the session header
    assert unit_http.server_for(p).alive()  # one server served the whole iteration
    assert p.k["runner"] == runner
