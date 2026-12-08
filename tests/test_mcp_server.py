# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError

from dira import labels as lab
from tests.fixtures.fake_cli import install
from tests.fixtures.parts import PIPELINE, World, region_of
from tests.fixtures.synthetic_run import ADVANCED

TOOLS = ["check", "contracts", "inspect", "run", "setup", "status", "stop"]


def test_setup_requires_a_complete_region_without_saving_partial_changes(
    tmp_path, world, monkeypatch
):
    from dira import config, mcp_server

    monkeypatch.setenv("DIRA_HOME", str(tmp_path))
    region = region_of(World(world)).as_dict()
    mcp_server.setup(imagery=[str(world)], classes=["a", "b"], region=region)
    before = (tmp_path / "config.toml").read_text()
    for bad in (region["bounds"], {}, {"crs": "EPSG:5070"}, {"bounds": region["bounds"]}):
        with pytest.raises(ToolError, match="nothing saved.*crs and bounds"):
            mcp_server.setup(region=bad, brief_text="not saved")
    assert (tmp_path / "config.toml").read_text() == before
    assert config.load(tmp_path).region.as_dict() == region
    assert not (tmp_path / "BRIEF.md").exists()


def test_tools_end_to_end(tmp_path, world, monkeypatch):
    claude = install(tmp_path, monkeypatch.setenv, "claude")
    install(tmp_path, monkeypatch.setenv)
    from dira import config

    home = tmp_path / "proj" / "dira"
    config.save(home, advanced={"timeout_s": ADVANCED["timeout_s"]}, runner={"effort": "low"})
    xdg = tmp_path / "xdg"
    (xdg / "dira").mkdir(parents=True)
    (xdg / "dira" / "config.toml").write_text('[runner]\nname = "copilot"\neffort = "high"\n')
    env = {**os.environ, "DIRA_HOME": str(home), "XDG_CONFIG_HOME": str(xdg)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "dira.mcp_server"], env=env)

    async def go():
        out = {}
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                out["tools"] = sorted(t.name for t in (await s.list_tools()).tools)
                out["prompts"] = [p.name for p in (await s.list_prompts()).prompts]
                out["resources"] = [str(r.uri) for r in (await s.list_resources()).resources]
                contracts = await s.read_resource("dira://contracts")
                out["contracts"] = getattr(contracts.contents[0], "text", "")
                for more in (False, True):
                    res = await s.call_tool("contracts", {"more": more})
                    out[f"contracts_tool_{more}"] = getattr(res.content[0], "text", "")
                more_res = await s.read_resource("dira://contracts/more")
                out["contracts_more"] = getattr(more_res.contents[0], "text", "")
                prompt = await s.get_prompt("map", {"imagery": str(world)})
                out["prompt"] = getattr(prompt.messages[0].content, "text", "")

                async def call(tool, **args):
                    res = await s.call_tool(tool, args)
                    assert not res.is_error, res.content
                    text = getattr(res.content[0], "text", "{}")
                    return res.structured_content or json.loads(text)

                async def follow():
                    st = await call("status", wait=True, timeout_s=90)
                    for _ in range(20):
                        if st["state"] != "running":
                            break
                        st = await call("status", wait=True, timeout_s=90)
                    return st

                out["inspect"] = await call("inspect", paths=[str(world.parent)])
                file = out["inspect"]["files"][0]
                out["setup"] = await call(
                    "setup",
                    imagery=[str(world)],
                    classes=["water", "forest", "field", "built"],
                    region={"crs": file["crs"], "bounds": file["bounds"]},
                    unit_m=10.0,
                    brief_text="# Area brief\nA synthetic world.\n# Labeling heuristics\nHue.",
                    labelers=4,
                    max_iters=1,
                    name="demo",
                )
                (home / "pipeline.py").write_text(PIPELINE)
                out["check"] = await call("check")
                out["trial"] = await call("run", trial=True, labelers=2)
                out["trial_status"] = await follow()
                out["stop"] = await call("stop")
        return out

    out = asyncio.run(go())
    assert out["tools"] == TOOLS and out["prompts"] == ["map"]
    assert out["resources"] == ["dira://contracts", "dira://contracts/more"]
    assert "## Sampler" in out["contracts"] and "two tools, `read`\nand `draw`" in out["contracts"]
    assert "def fit(self, labels, encoder)" in out["contracts"]
    assert out["contracts_tool_False"] == out["contracts"]
    assert out["contracts_tool_True"] == out["contracts_more"]
    assert (
        out["prompt"].startswith(f"Map {world} with DIRA.") and "catch-all class" in out["prompt"]
    )
    files = out["inspect"]["files"]
    assert out["inspect"]["n_files"] == 1 and files[0]["width"] == 256
    assert out["inspect"]["missing"] == ["imagery", "classes", "region"]
    saved = out["inspect"]["saved"]["runner"]
    assert (saved["name"], saved["effort"]) == ("copilot", "low")
    found = out["inspect"]["runners"]
    assert [r["name"] for r in found] == ["copilot", "claude"]
    assert found[0]["version"] == "0.0.1-2" and found[0]["default_model"] == "gpt-6-astra"
    assert os.path.normcase(found[1]["path"]) == os.path.normcase(claude)
    assert out["setup"]["next"].startswith("write dira/pipeline.py")
    assert "estimate_usd" not in out["setup"] and not out["setup"]["warnings"]
    assert (home / "BRIEF.md").read_text().startswith("# Area")
    c = out["check"]
    assert c["ok"] and c["pipeline"]["unit_m"] == 10.0, c["errors"]
    assert c["encoder"]["layout"] == [64, 64] and c["encoder"]["windows"] == 1
    assert c["failed"] is None and "labelers" in c["untested"]
    assert out["trial"]["pid"]
    assert Path(out["trial"]["run_root"]).parts[-2:] == ("runs", "demo-trial")
    st = out["trial_status"]
    assert st["run"] == "demo-trial" and st["state"] == "done", st
    assert (st["iteration"], st["of"]) == (2, 2) and st["latest"]["n_labels"] >= 2
    assert {"labels_added", "changed", "tokens", "usd"} <= st["latest"].keys()
    assert st["tokens"]["input"] > 0
    outputs = {Path(p).name: Path(p) for p in st["outputs"]}
    assert outputs.keys() == {"map.tif", "labels.parquet", "report.md"}
    labels = lab.load(outputs["labels.parquet"])
    assert labels["label"].notna().sum() >= 2
    assert set(labels["label"].dropna()) <= {"water", "forest", "field", "built"}
    assert st["next"].startswith("show the trial's labels")
    assert out["stop"]["state"] != "running"
