# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import asyncio
import io
import json
import re
import uuid
from dataclasses import asdict
from typing import Any

import numpy as np
from PIL import Image


def png_array(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def is_red(arr: np.ndarray) -> np.ndarray:
    return (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 0)


def labeler_read(run, pick=None) -> Any:
    from dira import labels, read
    from dira.job import Job

    job = Job(run.pipeline, pick or center_pick(run), committed=labels.load(run.root / labels.FILE))
    return read.tool(job, run.pipeline.datasets)


def center_pick(run) -> Any:
    from rasterio.warp import transform

    from dira.samplers import Pick

    west, south, east, north = run.pipeline.region.bounds
    crs = run.pipeline.region.crs
    (lon,), (lat,) = transform(crs, "EPSG:4326", [(west + east) / 2], [(south + north) / 2])
    return Pick(float(lon), float(lat), 10 * run.pipeline.unit_m)


def job_dir(run, pick=None, job="j0_00"):
    from dira.agents.unit_server import PICK

    directory = run.it_dir() / "runs" / "label" / job
    directory.mkdir(parents=True, exist_ok=True)
    (directory / PICK).write_text(json.dumps(asdict(pick or center_pick(run))))
    return directory


def serve(run, run_dir) -> tuple[str, str]:
    from dira.agents import unit_server

    srv = unit_server.server_for(run)
    token = uuid.uuid4().hex
    srv.bind(token, run_dir)
    return srv.url, token


def call(spec, fn):
    from mcp import ClientSession
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    from dira.agents import unit_server

    url, token = spec

    async def go():
        async with create_mcp_http_client(headers={unit_server.HEADER: token}) as client:
            async with streamable_http_client(url, http_client=client) as streams:
                async with ClientSession(streams[0], streams[1]) as s:
                    await s.initialize()
                    return await fn(s)

    return asyncio.run(go())


def process_result(directory, ok=True):
    from dira.agents.runner import AgentJobResult

    result = AgentJobResult(ok, {} if ok else None, cost_usd=0.25, note="" if ok else "failed")
    (directory / "result.json").write_text(json.dumps(asdict(result)))


def documented_dataset() -> Any:
    from dira.mcp_server import CONTRACTS

    fence = "`" * 3
    blocks = re.findall(rf"{fence}python\n(.*?){fence}", CONTRACTS, re.S)
    block = next((b for b in blocks if "class Noise(Dataset)" in b), None)
    assert block, "the contracts resource lost its Dataset example"
    ns: dict = {}
    exec(block, ns)  # noqa: S102
    return ns["Noise"]
