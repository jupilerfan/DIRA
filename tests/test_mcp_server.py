# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The head-agent server: inspect, setup, check, run, status, stop over stdio, end to end on the
demo world with the fake CLI."""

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

TOOLS = ["check", "inspect", "run", "setup", "status", "stop"]


def test_tools_end_to_end(tmp_path, world, monkeypatch):
    install(tmp_path, monkeypatch.setenv)
    from dira import config

    home = tmp_path / "proj" / "dira"
    config.save(home, advanced=ADVANCED, runner={"name": "copilot"})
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

                out["inspect"] = await call("inspect", image=str(world))
                out["setup_1px"] = await call(
                    "setup", image=str(world), classes=["water", "land"], name="fine"
                )
                out["setup"] = await call(
                    "setup",
                    image=str(world),
                    classes=["water", "forest", "field", "built"],
                    description="a synthetic hue-coded world",
                    unit_m=10.0,
                    block_m=160.0,
                    brief_text="# Area brief\nA synthetic world.\n# Labeling heuristics\nHue.",
                    labelers=4,
                    max_iters=1,
                    iters_per_epoch=1,
                    name="demo",
                )
                (home / "pipeline.py").write_text(
                    (home / "pipeline.py")
                    .read_text()
                    .replace("RandomForestTrainer()", "RandomForestTrainer(n_estimators=50)")
                )
                out["check"] = await call("check")
                out["run"] = await call("run")
                st = await call("status", wait=True, timeout_s=90)
                for _ in range(20):
                    if st["finished"] or st["error"] or not st["running"]:
                        break
                    st = await call("status", wait=True, timeout_s=90)
                out["status"] = st
                out["stop"] = await call("stop")
        return out

    out = asyncio.run(go())
    assert out["tools"] == TOOLS and out["prompts"] == ["map"]
    assert out["resources"] == ["dira://contracts"] and "## Sampler" in out["contracts"]
    assert out["inspect"]["width"] == 256 and out["inspect"]["suggest"]["unit_px"] == 1
    assert out["inspect"]["missing"] == ["image", "classes", "brief"]
    assert out["setup_1px"]["grid"]["unit_m"] == 2.5  # one pixel per unit, saved to config
    assert out["setup"]["grid"]["unit_m"] == 10.0
    assert out["inspect"]["suggest"]["block_units"] == 32  # 8 blocks across the 256 px world
    assert (out["setup"]["grid"]["block_m"], out["setup"]["grid"]["n_blocks"]) == (160.0, 16)
    assert out["inspect"]["effective"]["runner"]["name"] == "copilot"
    assert out["setup_1px"]["pipeline_written"] and out["setup"]["grid"]["side"] == 64
    assert out["setup"]["brief"] == "provided"
    assert (home / "BRIEF.md").read_text().startswith("# Area")
    assert out["setup"]["constants"]["batch_size"] == 4 and out["setup"]["next"] == "check"
    assert out["setup"]["constants"]["iters_per_epoch"] == 1  # one judge for the one iteration
    assert out["setup"]["estimate_usd"] == round(4 * 0.17 + 0.40, 2)
    assert out["check"]["ok"], out["check"]["errors"]
    assert out["run"]["pid"] and Path(out["run"]["log"]).exists()
    st = out["status"]
    assert st["finished"] is True and st["error"] is None, st
    assert st["history"][0]["n_labels"] >= 3 and "cv_f1" in st["history"][0]
    assert st["progress"]["iterations_done"] == 1 and len(st["history"]) == 1
    assert {Path(p).name for p in st["out"]} == set(export.FILES.values())
    assert out["stop"]["running"] is False
