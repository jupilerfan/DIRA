# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The server end to end over stdio with the fake CLI: inspect the files, save the settings,
write pipeline.py, check it, prove the loop on a trial run, then start and stop the big run."""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from dira import export
from tests.conftest import ADVANCED
from tests.fixtures.fake_cli import install
from tests.fixtures.parts import PIPELINE

TOOLS = ["check", "inspect", "run", "setup", "status", "stop"]


def test_tools_end_to_end(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    from dira import config

    home = tmp_path / "proj" / "dira"
    config.save(home, advanced={"timeout_s": ADVANCED["timeout_s"]}, runner={"name": "copilot"})
    env = {**os.environ, "DIRA_HOME": str(home)}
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
                out["setup"] = await call(
                    "setup",
                    imagery=[str(world)],
                    classes=["water", "forest", "field", "built"],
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
                out["big"] = await call("run")
                out["big_status"] = await call("status")
                out["stop"] = await call("stop")
        return out

    out = asyncio.run(go())
    assert out["tools"] == TOOLS and out["prompts"] == ["map"]
    assert out["resources"] == ["dira://contracts", "dira://contracts/more"]
    assert "## Sampler" in out["contracts"]
    files = out["inspect"]["files"]
    assert out["inspect"]["n_files"] == 1 and files[0]["width"] == 256
    assert out["inspect"]["missing"] == ["imagery", "classes"]
    assert out["inspect"]["saved"]["runner"]["name"] == "copilot"
    assert out["setup"]["next"].startswith("write dira/pipeline.py")
    assert "estimate_usd" not in out["setup"] and not out["setup"]["warnings"]
    assert (home / "BRIEF.md").read_text().startswith("# Area")
    c = out["check"]
    assert c["ok"] and c["pipeline"]["unit_m"] == 10.0, c["errors"]
    assert c["encoder"]["layout"] == [64, 64] and c["encoder"]["windows"] == 1
    assert c["failed"] is None and "labelers" in c["untested"]
    assert out["trial"]["pid"] and out["trial"]["run_root"].endswith("runs/demo-trial")
    st = out["trial_status"]
    assert st["run"] == "demo-trial" and st["state"] == "done", st
    assert (st["iteration"], st["of"]) == (2, 2) and st["latest"]["n_labels"] >= 2
    assert {"labels_added", "changed", "tokens", "usd"} <= st["latest"].keys()
    assert st["tokens"]["input"] > 0
    assert {Path(p).name for p in st["outputs"]} == set(export.FILES.values())
    assert st["next"].startswith("show the trial's labels")
    assert not out["big"]["resumed"] and out["big"]["run_root"].endswith("runs/demo")
    assert out["big_status"]["run"] == "demo"  # status follows the run started last
    assert out["stop"]["state"] != "running"
