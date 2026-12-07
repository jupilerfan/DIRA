# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import getpass
import os
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

USER = getpass.getuser()
os.environ["DIRA_CACHE"] = str(Path(tempfile.gettempdir()) / f"dira-cache-tests-{USER}")
os.environ["XDG_CONFIG_HOME"] = str(Path(tempfile.gettempdir()) / f"dira-xdg-tests-{USER}")
os.environ["COPILOT_HOME"] = str(Path(tempfile.gettempdir()) / f"dira-copilot-tests-{USER}")
os.environ["XDG_CACHE_HOME"] = str(Path(tempfile.gettempdir()) / f"dira-cache-tests-{USER}")
for _var in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "CODESPACES"):
    os.environ.pop(_var, None)
# parallel workers on a loaded machine draw slowly; that is not a failure
settings.register_profile("dira", suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("dira")
THREADS = 2
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, str(THREADS))

HEAVY = (
    "test_loop_synthetic.py",
    "test_mcp_server.py",
    "test_unit_server.py",
    "test_runctl.py",
    "test_run_snapshot.py",
    "test_label.py",
    "test_check.py",
    "test_dataset_contract.py",
    "test_train.py",
)
TESTS = Path(__file__).parent
CLIS = ("copilot", "claude", "codex")
GUARD = r"""#!python
import sys
sys.exit("test forgot tests.fixtures.fake_cli.install; refusing to run the real {name}")
"""


def pytest_configure(config):
    if hasattr(config.option, "loadscopereorder"):
        config.option.loadscopereorder = False


def pytest_xdist_auto_num_workers(config):
    if "PYTEST_XDIST_AUTO_NUM_WORKERS" in os.environ:
        return None
    return max(1, (os.cpu_count() or THREADS) // THREADS)


def pytest_collection_modifyitems(session, config, items):
    rank = {name: i for i, name in enumerate(HEAVY)}
    items.sort(key=lambda it: rank.get(Path(it.path).relative_to(TESTS).as_posix(), len(HEAVY)))


@pytest.fixture(autouse=True)
def close_servers():
    yield
    from dira.agents import unit_server

    unit_server.stop_all()


@pytest.fixture(autouse=True)
def no_real_cli(tmp_path_factory, monkeypatch):
    bindir = tmp_path_factory.getbasetemp() / "no-cli"
    bindir.mkdir(exist_ok=True)
    from tests.fixtures.fake_cli import native_exe

    for name in CLIS:
        exe = bindir / name
        if os.name == "nt":
            if not exe.with_suffix(".exe").exists():
                native_exe(bindir, name, GUARD.format(name=name))
        elif not exe.exists():
            exe.write_text(GUARD.format(name=name).replace("python", sys.executable, 1))
            exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("DIRA_HOME", raising=False)
    monkeypatch.setattr("dira.agents.runner.RETRY_SLEEP_S", 0.0)


@pytest.fixture(scope="session")
def world(tmp_path_factory) -> Path:
    from tests.fixtures.world import make_world

    return make_world(tmp_path_factory.mktemp("world") / "demo.tif", size=256)


@pytest.fixture
def project_dir(tmp_path: Path, world: Path):
    from tests.fixtures.synthetic_run import make_project_dir

    return make_project_dir(tmp_path / "dira", world)


@pytest.fixture
def synthetic_run(project_dir):
    from dira import loop
    from dira.run import Run

    cfg = project_dir
    loop.create(cfg.run_root, cfg)
    return Run(cfg.run_root)
