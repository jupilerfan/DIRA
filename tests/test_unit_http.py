# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The run's HTTP unit server: one endpoint, the `X-Dira-Session` header picks the job."""

import json
import urllib.request

import pytest

from dira.agents.unit_http import HEADER, UnitHttpServer
from dira.memory import Memory


@pytest.fixture
def server(synthetic_project):
    srv = UnitHttpServer(synthetic_project).start()
    yield srv
    srv.stop()


def post(srv, token, method, params):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        HEADER: token,
    }
    req = urllib.request.Request(srv.url, data=body.encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["result"]


def text(result) -> str:
    return "\n".join(c["text"] for c in result["content"] if c["type"] == "text")


def test_header_routes_each_call_to_its_job(server, synthetic_project, tmp_path):
    p = synthetic_project
    tid = Memory(p.root).add("label", "", "system", 0, unit=5)
    names = {t["name"] for t in post(server, "any", "tools/list", {})["tools"]}
    assert names == {"read", "read_memory", "claim_task", "write_memory", "review_mistake"}
    server.bind("a", tmp_path / "ja")
    server.bind("b", tmp_path / "jb")
    granted = post(server, "a", "tools/call", {"name": "claim_task", "arguments": {"tasks": [tid]}})
    assert not granted["isError"] and f"granted {tid}" in text(granted)
    unbound = post(server, "b", "tools/call", {"name": "read", "arguments": {}})
    assert unbound["isError"] and "claim a task" in text(unbound)
    lon, lat = p.pipeline.dataset.center(5)
    at_site = {"name": "read", "arguments": {"lon": lon, "lat": lat}}
    table = post(server, "a", "tools/call", at_site)
    assert not table["isError"] and "n_px" in text(table)
    nobody = post(server, "zzz", "tools/call", {"name": "read", "arguments": {}})
    assert nobody["isError"] and "bound to no job" in text(nobody)
    logged = lambda d: [json.loads(x)["tool"] for x in (d / "tools.jsonl").read_text().splitlines()]  # noqa: E731
    assert logged(tmp_path / "ja") == ["claim_task", "read"] and logged(tmp_path / "jb") == ["read"]
    held = Memory(p.root).held("ja")  # the job's id is its run dir's name
    assert held is not None and held.id == tid
    server.unbind("a")
    gone = post(server, "a", "tools/call", {"name": "read", "arguments": {}})
    assert gone["isError"] and "bound to no job" in text(gone)
