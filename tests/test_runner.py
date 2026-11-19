# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The runner drives a headless CLI: exact flags per adapter, answer and usage parsing, caching,
schema validation, the tool-evidence rule and the retry ladder, over the three fakes."""

import json
import threading
import time
import uuid

import pytest
from PIL import Image

from dira.agents import runners
from dira.agents.runner import Job, McpSpec, kill_live, read_jsonl, run_job, scratch_home
from dira.agents.runners.copilot import TOKEN_ENV, own_home_sign_in
from dira.annotator import Classify
from tests.fixtures.fake_cli import CLIS, calls, install
from tests.fixtures.stub_unit_server import Stub

TOOLS = ("read", "read_memory", "pin", "write_memory")
ASK_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "required": ["score"],
}
LABEL_PROMPT = (
    "Correctly annotate one task so that we build an excellent map of demo.\n\n"
    "# Brief\nA stub.\n# Your task\nM0001 · label · unit: 5 · tile: r0c0 · path: 1/1\n\n"
    "# What to answer\nClasses: water, forest, field, built, or unknown.\n"
    "Label the square outlined in red.\n\n# How to work\n"
)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DIRA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("FAKE_ASK", json.dumps({"score": 5}))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield
    runners.reset()


@pytest.fixture(scope="module")
def stub():
    s = Stub()
    yield s
    s.close()


def labeler(tmp_path, stub, name="j1"):
    run_dir = tmp_path / name
    token = uuid.uuid4().hex
    stub.bind(token, run_dir)
    mcp = McpSpec(url=stub.url, headers=(("X-Dira-Session", token),))
    return Job(LABEL_PROMPT, run_dir, Classify.schema, mcp=mcp, tools=TOOLS)


def ask(tmp_path, name="ask"):
    """A sampler's `ctx.ask` job: no tools, one image."""
    png = tmp_path / "sheet_src.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(png)
    return Job("Review the map of demo.", tmp_path / name, ASK_SCHEMA, image=png)


def argv_of(job):
    # the fake writes argv.json where the CLI would look: the run dir, or the image's dir for
    # Claude (a job without tools names no run dir at all)
    for d in (job.run_dir, job.image.parent if job.image else job.run_dir):
        if (d / "argv.json").exists():
            return json.loads((d / "argv.json").read_text())
    raise FileNotFoundError(f"no argv.json under {job.run_dir}")


def after(argv, flag):
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize("cli", CLIS)
def test_labeler_flags_answer_and_usage(cli, tmp_path, monkeypatch, stub):
    install(tmp_path, monkeypatch.setenv, cli)
    job = labeler(tmp_path, stub)
    res = run_job(job, runners.get(cli))
    assert res.ok and res.attempts == 1 and res.data and res.data["label"] == "water"
    assert res.runner == cli
    lines = (job.run_dir / "tools.jsonl").read_text().splitlines()
    logged = [json.loads(x)["tool"] for x in lines]
    assert logged[:2] == ["read", "read"]  # the task is in the prompt: no memory read
    argv = argv_of(job)
    if cli == "copilot":
        assert after(argv, "--model") == "gpt-6-astra"
        assert after(argv, "--reasoning-effort") == "high" and "--effort" not in argv
        assert after(argv, "--disable-mcp-server") == "dira"
        assert after(argv, "--allow-tool") == "unit" and "--allow-all-tools" not in argv
        for flag in ("--no-auto-update", "--no-custom-instructions", "--allow-all-urls"):
            assert flag in argv
        i = argv.index("--available-tools")
        assert argv[i + 1 : i + 3] == ["unit-read", "unit-read_memory"]
        assert after(argv, "--additional-mcp-config") == f"@{job.run_dir / 'mcp.json'}"
        assert after(argv, "--log-dir") == str(job.run_dir)
        assert res.tokens["output"] == 800 and res.tokens["reasoning"] == 300
        assert res.premium_requests == 1
        assert res.cost_usd is None  # Copilot reports no dollars; DIRA keeps no prices
        mcp = json.loads((job.run_dir / "mcp.json").read_text())["mcpServers"]["unit"]
        assert mcp["type"] == "http" and mcp["url"] == stub.url and mcp["tools"] == ["*"]
    elif cli == "claude":
        assert after(argv, "--model") == "sonnet" and after(argv, "--effort") == "high"
        assert after(argv, "--output-format") == "stream-json" and "--verbose" in argv
        assert json.loads(after(argv, "--json-schema")) == Classify.schema
        assert after(argv, "--mcp-config") == str(job.run_dir / "mcp.json")
        assert "--strict-mcp-config" in argv and "--bare" not in argv
        assert after(argv, "--allowedTools") == "WebSearch,WebFetch,mcp__unit__*"
        assert after(argv, "--tools") == "WebSearch,WebFetch"
        assert after(argv, "--permission-mode") == "dontAsk"
        assert "--max-turns" not in argv
        assert res.tokens == {
            "input": 1000,
            "output": 500,
            "cache_read": 2000,
            "cache_write": 4000,
            "reasoning": 0,
        }
        assert res.cost_usd == pytest.approx(0.0123)
        mcp = json.loads((job.run_dir / "mcp.json").read_text())["mcpServers"]["unit"]
        assert mcp["type"] == "http" and "tools" not in mcp
    else:
        assert argv[0] == "exec" and "--json" in argv and "-m" not in argv
        assert after(argv, "--output-schema") == str(job.run_dir / "schema.json")
        assert after(argv, "-o") == str(job.run_dir / "last.json")
        assert after(argv, "--sandbox") == "read-only" and not any("dangerously" in a for a in argv)
        for flag in ("--ignore-user-config", "--ephemeral", "--skip-git-repo-check"):
            assert flag in argv
        confs = [argv[i + 1] for i, a in enumerate(argv) if a == "-c"]
        assert "features.shell_tool=false" in confs and 'web_search="live"' in confs
        assert 'approval_policy="never"' in confs
        assert 'mcp_servers.unit.default_tools_approval_mode="approve"' in confs
        assert "mcp_servers.unit.required=true" in confs
        assert f'mcp_servers.unit.url="{stub.url}"' in confs
        assert argv[1].startswith("Correctly annotate one task")  # prompt first, before -i
        assert res.tokens == {
            "input": 1000,
            "output": 500,
            "cache_read": 2000,
            "cache_write": 4000,
            "reasoning": 300,
        }
        assert res.cost_usd is None
    saved = json.loads((job.run_dir / "result.json").read_text())
    assert saved["ok"] and saved["data"] == res.data and saved["runner"] == cli


@pytest.mark.parametrize("cli", CLIS)
def test_ask_job_gets_its_one_image(cli, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, cli)
    job = ask(tmp_path)
    res = run_job(job, runners.get(cli), effort="max")
    assert res.ok and res.data and res.data["score"] == 5 and res.attempts == 1
    argv = argv_of(job)
    image = str(job.image)
    if cli == "copilot":
        assert after(argv, "--available-tools") == "web_search"
        assert after(argv, "--attachment") == image
        assert "--additional-mcp-config" not in argv and after(argv, "--reasoning-effort") == "max"
    elif cli == "claude":
        assert after(argv, "--tools") == "Read,WebSearch,WebFetch"
        assert after(argv, "--add-dir") == str(tmp_path) and "--mcp-config" not in argv
        assert (job.run_dir / "prompt.md").read_text().startswith(f"Read {job.image} first")
        events = read_jsonl((job.run_dir / "cc.jsonl"))
        reads = [e for e in events if e.get("type") == "assistant"]
        assert reads and reads[0]["message"]["content"][0]["name"] == "Read"
    else:
        assert after(argv, "-i") == image and not any(a.startswith("mcp_servers") for a in argv)
        assert 'model_reasoning_effort="xhigh"' in argv


@pytest.mark.parametrize("cli", CLIS)
def test_every_job_gets_the_clis_web_tools(cli, tmp_path, monkeypatch, stub):
    install(tmp_path, monkeypatch.setenv, cli)
    lab, jud = labeler(tmp_path, stub), ask(tmp_path)
    assert run_job(lab, runners.get(cli)).ok and run_job(jud, runners.get(cli)).ok
    for job in (lab, jud):
        argv = argv_of(job)
        if cli == "copilot":
            i = argv.index("--available-tools")
            assert {"web_search", "web_fetch"} <= set(argv[i + 1 :])
            assert "--allow-all-urls" in argv and "--disable-builtin-mcps" not in argv
            assert "--allow-all-tools" not in argv
        elif cli == "claude":
            want = "WebSearch,WebFetch" if job is lab else "Read,WebSearch,WebFetch"
            assert after(argv, "--tools") == want
            assert after(argv, "--allowedTools").startswith("WebSearch,WebFetch")
        else:
            assert 'web_search="live"' in argv and "features.shell_tool=false" in argv
    if cli == "claude":
        assert after(argv_of(lab), "--allowedTools") == "WebSearch,WebFetch,mcp__unit__*"


@pytest.mark.parametrize("cli", CLIS)
def test_a_job_without_the_web_gets_no_web_tools(cli, tmp_path, monkeypatch, stub):
    install(tmp_path, monkeypatch.setenv, cli)
    job = labeler(tmp_path, stub)
    job.web = False
    assert run_job(job, runners.get(cli)).ok
    argv = argv_of(job)
    if cli == "copilot":
        assert not {"web_search", "web_fetch"} & set(argv[argv.index("--available-tools") :])
        assert "--disable-builtin-mcps" in argv and "--allow-all-urls" not in argv
    elif cli == "claude":
        assert after(argv, "--tools") == "" and after(argv, "--allowedTools") == "mcp__unit__*"
    else:
        assert 'web_search="disabled"' in argv


def test_claude_bare_only_with_api_key(tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    job = ask(tmp_path)
    assert run_job(job, runners.get("claude")).ok
    assert "--bare" in argv_of(job)


def test_claude_ask_that_never_reads_its_image_is_retried(tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "claude", FAKE_MODE="noview")
    res = run_job(ask(tmp_path), runners.get("claude"))
    assert not res.ok and res.attempts == 3 and res.data is None
    assert res.note == "tool server: never read the attached image"


def test_claude_falls_back_to_fenced_json_without_structured_output(tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "claude", FAKE_MODE="noschema")
    res = run_job(ask(tmp_path), runners.get("claude"))
    assert res.ok and res.data and res.data["score"] == 5


@pytest.mark.parametrize("cli", CLIS)
def test_cached_result_is_not_rerun(cli, tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, cli)
    run_job(ask(tmp_path), runners.get(cli))
    assert calls(tmp_path) == 1
    run_job(ask(tmp_path), runners.get(cli))
    assert calls(tmp_path) == 1


@pytest.mark.parametrize("cli", CLIS)
def test_schema_rejection_and_retry_on_rate_limit(cli, tmp_path, monkeypatch):
    monkeypatch.setattr("dira.agents.runner.time.sleep", lambda _: None)
    install(tmp_path, monkeypatch.setenv, cli, FAKE_MODE="malformed")
    res = run_job(ask(tmp_path, "bad"), runners.get(cli))
    assert not res.ok and res.note.startswith("schema") and res.attempts == 2
    install(tmp_path, monkeypatch.setenv, cli, FAKE_MODE="error")
    res = run_job(ask(tmp_path, "err"), runners.get(cli))
    assert not res.ok and res.attempts == 2 and "rate limit" in res.note


@pytest.mark.parametrize("cli", CLIS)
def test_startup_429_backs_off_and_succeeds(cli, tmp_path, monkeypatch, stub):
    flaky = tmp_path / "flaky"
    flaky.write_text("2")  # the first two starts fail like a model list under load
    install(tmp_path, monkeypatch.setenv, cli, FAKE_429_FILE=str(flaky))
    slept: list[float] = []
    monkeypatch.setattr("dira.agents.runner.time.sleep", slept.append)
    res = run_job(labeler(tmp_path, stub, "s429"), runners.get(cli))
    assert res.ok and res.attempts == 3 and calls(tmp_path) == 3
    backoff = [t for t in slept if t >= 3]
    assert len(backoff) == 2 and backoff[1] > backoff[0]


@pytest.mark.parametrize("cli", CLIS)
def test_tool_server_failure_is_retried_and_never_a_label(cli, tmp_path, monkeypatch, stub):
    install(tmp_path, monkeypatch.setenv, cli, FAKE_MODE="mcpfail")
    res = run_job(labeler(tmp_path, stub, "m1"), runners.get(cli))
    assert not res.ok and res.attempts == 3 and res.note.startswith("tool server:")
    assert res.data is None and calls(tmp_path) == 3


@pytest.mark.parametrize("cli", CLIS)
def test_answer_without_a_tool_call_is_never_a_label(cli, tmp_path, monkeypatch, stub):
    install(tmp_path, monkeypatch.setenv, cli, FAKE_MODE="blind")
    res = run_job(labeler(tmp_path, stub, "blind"), runners.get(cli))
    assert not res.ok and res.attempts == 3 and res.data is None
    assert res.note == "tool server: no call reached the tool server"
    assert not (tmp_path / "blind" / "tools.jsonl").exists()


def test_timeout_kills_the_process(tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "copilot", FAKE_MODE="sleep", FAKE_SLEEP="30")
    t0 = time.time()
    res = run_job(ask(tmp_path, "slow"), runners.get("copilot"), timeout_s=1, max_attempts=1)
    assert not res.ok and time.time() - t0 < 10


def test_kill_live_stops_running_jobs(tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "codex", FAKE_MODE="sleep", FAKE_SLEEP="30")
    out: list = []
    th = threading.Thread(
        target=lambda: out.append(
            run_job(ask(tmp_path, "live"), runners.get("codex"), timeout_s=60, max_attempts=1)
        )
    )
    th.start()
    deadline = time.time() + 10
    while not (tmp_path / "live" / "argv.json").exists() and time.time() < deadline:
        time.sleep(0.05)
    t0 = time.time()
    kill_live()
    th.join(timeout=10)
    assert not th.is_alive() and time.time() - t0 < 8 and not out[0].ok


def test_scratch_cwd_is_outside_the_run_dir_and_removed(tmp_path, monkeypatch):
    install(tmp_path, monkeypatch.setenv, "copilot")
    run_job(ask(tmp_path), runners.get("copilot"))
    assert (tmp_path / "cache" / "cwd").exists() and not list(
        (tmp_path / "cache" / "cwd").iterdir()
    )


def copilot_login(home, tokens):
    """A user's Copilot home with hooks and the config.json `copilot login` writes."""
    (home / "hooks").mkdir(parents=True)
    (home / "hooks" / "session-start.sh").write_text("#!/bin/sh\n")
    user = {"host": "https://github.com", "login": "octo"}
    state = {"lastLoggedInUser": user, "copilotTokens": tokens}
    (home / "config.json").write_text("// managed by the CLI\n" + json.dumps(state))
    return home


def test_copilot_job_runs_from_a_scratch_home_not_the_users(tmp_path, monkeypatch):
    # the user's hooks, plugins and MCP servers load from their home: a job never starts there
    install(tmp_path, monkeypatch.setenv, "copilot")
    for k in TOKEN_ENV:
        monkeypatch.delenv(k, raising=False)
    mine = copilot_login(tmp_path / "copilot", {"https://github.com:octo": "gho_stored"})
    monkeypatch.setenv("COPILOT_HOME", str(mine))
    before = sorted(p.name for p in mine.rglob("*"))
    job = ask(tmp_path)
    runner = runners.get("copilot")
    assert runner.env(job)["COPILOT_GITHUB_TOKEN"] == "gho_stored"
    assert run_job(job, runner).ok
    started_in = json.loads((job.run_dir / "home.json").read_text())
    assert started_in == str(scratch_home(job.run_dir)) and started_in != str(mine)
    assert not list((tmp_path / "cache" / "home").iterdir())  # removed with the scratch cwd
    assert sorted(p.name for p in mine.rglob("*")) == before


@pytest.mark.parametrize(
    "named, stored, expected",
    [
        ({}, True, {"COPILOT_GITHUB_TOKEN": "gho_stored"}),
        ({"GH_TOKEN": "ghp_named"}, True, {}),  # the CLI reads the user's variable itself
        ({"GITHUB_TOKEN": "ghs_ci"}, False, {}),
        # Codespaces injects a GITHUB_TOKEN the CLI ranks under a stored sign-in
        ({"GITHUB_TOKEN": "ghu_injected", "CODESPACES": "true"}, True, "stored"),
        ({}, False, None),  # the sign-in is in the system keychain: DIRA cannot pass it on
    ],
)
def test_copilot_sign_in_for_a_scratch_home(named, stored, expected, tmp_path, monkeypatch):
    tokens = {"https://github.com:octo": "gho_stored", "https://ghe.example:octo": "gho_other"}
    mine = copilot_login(tmp_path / "copilot", tokens if stored else {})
    if expected == "stored":
        expected = {"COPILOT_GITHUB_TOKEN": "gho_stored"}
    assert own_home_sign_in({"COPILOT_HOME": str(mine), **named}) == expected
    for k in (*TOKEN_ENV, "CODESPACES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COPILOT_HOME", str(mine))
    for k, v in named.items():
        monkeypatch.setenv(k, v)
    env = runners.get("copilot").env(ask(tmp_path))
    if expected is None:  # without a sign-in to pass on, the job keeps the user's home
        assert "COPILOT_HOME" not in env and "COPILOT_GITHUB_TOKEN" not in env
    else:
        assert env["COPILOT_HOME"] != str(mine) and env.get("COPILOT_GITHUB_TOKEN") == (
            expected.get("COPILOT_GITHUB_TOKEN")
        )


def test_detect_lists_installed_clis_in_order(tmp_path, monkeypatch):
    for cli in ("codex", "claude"):
        install(tmp_path, monkeypatch.setenv, cli)
    runners.reset()
    found = runners.detect()
    assert [f["name"] for f in found] == ["claude", "codex"]
    assert found[0]["version"] == "0.0.2" and found[1]["version"] == "0.0.3"
    assert found[0]["default_model"] == "sonnet" and found[1]["default_model"] is None
    assert runners.default_name() == "claude"
    install(tmp_path, monkeypatch.setenv, "copilot")
    runners.reset()
    assert runners.detect()[0] == {
        "name": "copilot",
        "path": str(tmp_path / "bin" / "copilot"),
        "version": "0.0.1-2",
        "default_model": "gpt-6-astra",
    }


def test_get_rejects_unknown_runner():
    with pytest.raises(ValueError, match="unknown runner"):
        runners.get("gemini")
