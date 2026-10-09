# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""One job's stream in each CLI's dialect becomes the same steps: reasoning, messages, tool
calls with the unit server's clock, the chips the agent saw, and the answer."""

import base64
import io
import json

import pytest
from PIL import Image

from dira import diagnostics


def _png() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 200, 0)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


PNG = _png()
CALLS = [
    {"t": 100.0, "tool": "memory", "args": {"path": None}, "ok": True, "dur_ms": 3},
    {"t": 101.0, "tool": "read", "args": {"buffer": 80.0}, "ok": True, "dur_ms": 15},
    {"t": 102.0, "tool": "note", "args": {"text": "hi", "path": ""}, "ok": True, "dur_ms": 1},
]
CAP = "image, 160 m across"
IMG = [{"type": "text", "text": CAP}, {"type": "image", "data": PNG}]


def cp_call(cid, name, args, result):
    start = {"toolCallId": cid, "toolName": f"unit-{name}", "mcpToolName": name, "arguments": args}
    done = {"toolCallId": cid, "success": True, "result": result}
    return [
        {"type": "tool.execution_start", "data": start},
        {"type": "tool.execution_complete", "data": done},
    ]


def cl_msg(*blocks):
    return {"type": "assistant", "message": {"content": list(blocks)}}


def cl_use(cid, name, args):
    return {"type": "tool_use", "id": cid, "name": f"mcp__unit__{name}", "input": args}


def cl_result(cid, content, error=False):
    block = {"type": "tool_result", "tool_use_id": cid, "content": content, "is_error": error}
    return {"type": "user", "message": {"content": [block]}}


def cx_item(kind, item):
    return {"type": kind, "item": item}


def cx_call(iid, name, args, content):
    item = {"id": iid, "type": "mcp_tool_call", "tool": name, "arguments": args}
    return [
        cx_item("item.started", item),
        cx_item("item.completed", item | {"result": {"content": content}, "error": None}),
    ]


COPILOT = [
    {"type": "user.message", "data": {"content": "label"}},
    *cp_call("a", "memory", {}, {"content": "digest"}),
    *cp_call("b", "read", {"buffer": 80}, {"content": CAP, "contents": IMG}),
    *cp_call("c", "note", {"text": "hi", "path": ""}, {"content": "noted"}),
    {"type": "assistant.message", "data": {"content": '```json\n{"label": "forest"}\n```'}},
    {"type": "assistant.reasoning", "data": {"content": "green means forest"}},
]
CLAUDE = [
    {"type": "system", "subtype": "init"},
    cl_msg({"type": "thinking", "thinking": ""}),
    cl_msg(cl_use("a0", "memory", {"path": "1"})),
    cl_result("a0", "<tool_use_error>bad JSON</tool_use_error>", error=True),
    cl_msg(cl_use("a", "memory", {})),
    cl_result("a", "digest"),
    cl_msg({"type": "text", "text": "Claiming the seed."}, cl_use("b", "read", {"buffer": 80})),
    cl_result("b", [IMG[0], {"type": "image", "source": {"type": "base64", "data": PNG}}]),
    cl_msg(cl_use("c", "note", {"text": "hi", "path": ""})),
    cl_result("c", "noted"),
    cl_msg(
        {"type": "tool_use", "id": "d", "name": "StructuredOutput", "input": {"label": "forest"}}
    ),
    {"type": "result", "subtype": "success"},
]
CODEX = [
    {"type": "turn.started"},
    cx_item("item.completed", {"id": "i0", "type": "agent_message", "text": "Reading memory."}),
    *cx_call("i1", "memory", {}, [{"type": "text", "text": "digest"}]),
    *cx_call("i2", "read", {"buffer": 80}, IMG),
    *cx_call("i3", "note", {"text": "hi"}, []),
    cx_item("item.completed", {"id": "i4", "type": "agent_message", "text": '{"label": "forest"}'}),
    {"type": "turn.completed", "usage": {}},
]


def run_dir(tmp_path, events):
    (tmp_path / "cc.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return tmp_path


def tools(steps):
    return [s for s in steps if s["k"] == "tool"]


def test_copilot_stream(tmp_path):
    steps = diagnostics.steps(run_dir(tmp_path, COPILOT), CALLS, "copilot")
    assert [s["k"] for s in steps] == ["tool", "tool", "tool", "think", "answer"]
    assert [s["name"] for s in tools(steps)] == ["memory", "read", "note"]
    assert [s["t"] for s in tools(steps)] == [100.0, 101.0, 102.0]
    assert steps[1]["imgs"][0]["src"].startswith("data:image/jpeg;base64,")
    assert steps[3]["text"] == "green means forest" and steps[4]["text"] == ""
    (tmp_path / "result.json").write_text(json.dumps({"runner": "copilot"}))
    assert steps[1]["imgs"][0]["n"] == 0
    assert diagnostics.images(tmp_path) == [("image/png", PNG)]  # as the agent saw it


def test_claude_stream_skips_rejected_calls_when_pairing(tmp_path):
    steps = diagnostics.steps(run_dir(tmp_path, CLAUDE), CALLS, "claude")
    memory = [s for s in tools(steps) if s["name"] == "memory"]
    assert [s["ok"] for s in memory] == [False, True] and memory[0]["t"] is None
    assert memory[1]["t"] == 100.0 and memory[1]["ms"] == 3
    read = next(s for s in tools(steps) if s["name"] == "read")
    assert read["t"] == 101.0 and len(read["imgs"]) == 1
    assert steps[0]["k"] == "think" and steps[0]["opaque"]
    assert [s["k"] for s in steps].count("say") == 1 and steps[-1]["name"] == "note"


def test_codex_stream(tmp_path):
    steps = diagnostics.steps(run_dir(tmp_path, CODEX), CALLS, "codex")
    assert [s["k"] for s in steps] == ["say", "tool", "tool", "tool", "answer"]
    assert [(s["name"], s["t"]) for s in tools(steps)] == [
        ("memory", 100.0),
        ("read", 101.0),
        ("note", 102.0),
    ]
    assert len(steps[2]["imgs"]) == 1 and steps[2]["imgs"][0]["cap"] == CAP


def test_log_alone_lists_the_calls(tmp_path):
    steps = diagnostics.steps(tmp_path, CALLS, None)
    assert [s["name"] for s in steps] == ["memory", "read", "note"]
    assert [s["args"] for s in steps] == [{}, {"buffer": 80.0}, {"text": "hi", "path": ""}]


def test_step_of_tolerates_the_truncated_duration():
    steps = [
        {"k": "tool", "name": "review", "t": 745.322, "ms": 18},
        {"k": "tool", "name": "read", "t": 749.464, "ms": 22},
    ]
    assert diagnostics.step_of(steps, 745.341) == 0  # the event landed 1 ms past the logged window
    assert diagnostics.step_of(steps, 747.0) is None


def test_acp_retains_the_images_seen_by_the_agent(tmp_path):
    def update(data):
        return {"method": "session/update", "params": {"update": data}}

    events = [
        update({"sessionUpdate": "tool_call", "toolCallId": "r", "title": "unit-read"}),
        update(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "r",
                "status": "completed",
                "content": [{"type": "content", "content": IMG[0]}],
                "rawOutput": {"contents": IMG},
            }
        ),
    ]
    steps = diagnostics.steps(run_dir(tmp_path, events), CALLS[1:2], "copilot")
    assert steps[0]["ok"] and steps[0]["text"] == CAP
    assert steps[0]["imgs"][0]["cap"] == CAP
    assert steps[0]["imgs"][0]["src"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("transport", ["acp", "cli"])
@pytest.mark.parametrize("with_tools", [False, True])
def test_profile_separates_prompt_from_startup_and_exit(tmp_path, transport, with_tools):
    if transport == "acp":
        events = [{"type": "result", "acp": {}, "t0": 102, "t1": 109}]
    else:
        events = [
            {"type": "model.call_start", "timestamp": "1970-01-01T00:01:42Z"},
            {"type": "model.call_finished", "timestamp": "1970-01-01T00:01:49Z"},
        ]
    run_dir(tmp_path, events)
    (tmp_path / "result.json").write_text(
        json.dumps({"t_start": 100, "t_end": 110, "ok": True, "attempts": 1})
    )
    calls = [{"t": 105, "tool": "read", "dur_ms": 1000}] if with_tools else []
    (tmp_path / "tools.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    spans, _ = diagnostics.job(tmp_path, 0, "label")
    totals = {
        cat: sum(s["t1"] - s["t0"] for s in spans if s["cat"] == cat)
        for cat in ("boot", "model", "tool", "exit", "job")
    }
    assert totals == {
        "boot": 2,
        "model": 6 if with_tools else 7,
        "tool": 1 if with_tools else 0,
        "exit": 1,
        "job": 10,
    }
