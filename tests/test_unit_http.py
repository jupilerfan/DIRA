# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The run's HTTP tool server: one endpoint, the `X-Dira-Session` header picks the job."""

import json
import urllib.request

import pytest

from dira.agents.unit_http import HEADER, UnitHttpServer
from dira.core import place
from dira.memory import Memory
from dira.quadtree import lonlat_of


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


def site(ds) -> tuple[float, float]:
    """The place at the centre of the world's square 5 (row 0, column 5 of 64)."""
    return place(*lonlat_of(ds, 5.5 / 64, 0.5 / 64))


def text(result) -> str:
    return "\n".join(c["text"] for c in result["content"] if c["type"] == "text")


def test_header_routes_each_call_to_its_job(server, synthetic_project, tmp_path):
    p = synthetic_project
    m = Memory(p.root)
    lon, lat = site(p.pipeline.dataset)
    tid = m.add("label", "", "system", 0, at=(lon, lat))
    m.claim(tid, "ja")  # the harness claims before the job starts; the job's id is its run dir's
    server.bind("a", tmp_path / "ja")
    server.bind("b", tmp_path / "jb")
    names = {t["name"] for t in post(server, "a", "tools/list", {})["tools"]}
    assert names == {"read", "read_memory", "write_memory"}
    unbound = post(server, "b", "tools/call", {"name": "read", "arguments": {}})
    assert unbound["isError"] and "no site yet" in text(unbound)
    at_site = {"name": "read", "arguments": {"lon": lon, "lat": lat}}
    table = post(server, "a", "tools/call", at_site)
    assert not table["isError"] and "n_px" in text(table)
    nobody = post(server, "zzz", "tools/call", {"name": "read", "arguments": {}})
    assert nobody["isError"] and "bound to no job" in text(nobody)
    logged = lambda d: [json.loads(x)["tool"] for x in (d / "tools.jsonl").read_text().splitlines()]  # noqa: E731
    assert logged(tmp_path / "ja") == ["read"] and logged(tmp_path / "jb") == ["read"]
    server.unbind("a")
    gone = post(server, "a", "tools/call", {"name": "read", "arguments": {}})
    assert gone["isError"] and "bound to no job" in text(gone)


def test_tool_discovery_and_calls_are_scoped_to_each_task(server, synthetic_project, tmp_path):
    m = Memory(synthetic_project.root)
    at = site(synthetic_project.pipeline.dataset)
    unit = m.add("label", "", "system", 0, at=at)
    region = m.add("label", "", "system", 0)
    m.claim(unit, "unit")
    m.claim(region, "region")
    server.bind("unit-token", tmp_path / "unit")
    server.bind("region-token", tmp_path / "region")
    for token, expected in (
        ("unit-token", {"read", "read_memory", "write_memory"}),
        ("region-token", {"read", "read_memory", "pin", "write_memory"}),
        ("unit-token", {"read", "read_memory", "write_memory"}),
    ):
        names = {t["name"] for t in post(server, token, "tools/list", {})["tools"]}
        assert names == expected
    denied = post(
        server, "unit-token", "tools/call", {"name": "pin", "arguments": {"x": 50, "y": 50}}
    )
    assert denied["isError"] and "this job has no pin tool" in text(denied)
    claims = m.claims()
    assert claims["unit"].at == at and claims["region"].at is None
