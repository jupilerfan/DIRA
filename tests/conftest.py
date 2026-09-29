# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared fixtures: the demo world as the test pipeline, a project on it, and PATH guards so no test
can reach a real coding CLI."""

import os
import tempfile
from pathlib import Path

import pytest

# Tests never share the machine-wide start throttle with paid runs on the same machine. Set
# before any dira import, since the throttle module reads it at import time.
os.environ["DIRA_THROTTLE_DIR"] = str(
    Path(tempfile.gettempdir()) / f"dira-throttle-tests-{os.getuid()}"
)
os.environ["DIRA_CACHE"] = str(Path(tempfile.gettempdir()) / f"dira-cache-tests-{os.getuid()}")
# and never the developer's ~/.config/dira: config.USER_PATH is read from this at import
os.environ["XDG_CONFIG_HOME"] = str(Path(tempfile.gettempdir()) / f"dira-xdg-tests-{os.getuid()}")
# nor ~/.cache/dira/cog, the fallback for a dataset built without a cache_dir
os.environ["XDG_CACHE_HOME"] = str(Path(tempfile.gettempdir()) / f"dira-cache-tests-{os.getuid()}")
# xdist workers each with BLAS and OpenMP threads for every core oversubscribe the box: two
# threads per process is several times faster in wall time. Set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

# xdist's loadfile scheduler queues files by test count; the long single-test loop files would
# queue last and chain onto one worker. Queue the heaviest first instead.
HEAVY = (
    "test_loop_synthetic.py",
    "test_loop_features.py",
    "test_epochs.py",
    "test_mcp_server.py",
    "test_runner.py",
    "test_unit_server.py",
    "test_runctl.py",
    "test_run_snapshot.py",
    "test_label.py",
    "test_check.py",
    "test_dataset_contract.py",
    "test_train.py",
    "test_valid_mask.py",
    "test_tiles.py",
)
TESTS = Path(__file__).parent
CLIS = ("copilot", "claude", "codex")
GUARD = r"""#!/bin/sh
echo "test forgot tests.fixtures.fake_cli.install; refusing to run the real {name}" >&2
exit 3
"""
# the loop tests' constants: one iteration of 12 fake jobs, short timeouts, a small budget
LABELERS = 12
ADVANCED = {"timeout_s": 60, "new_cells_per_iter": 3, "iters_per_epoch": 1}  # judge each iteration


def pytest_configure(config):
    if hasattr(config.option, "loadscopereorder"):
        config.option.loadscopereorder = False


def pytest_collection_modifyitems(session, config, items):
    rank = {name: i for i, name in enumerate(HEAVY)}
    items.sort(key=lambda it: rank.get(Path(it.path).relative_to(TESTS).as_posix(), len(HEAVY)))


@pytest.fixture(autouse=True)
def close_pools():
    """A run's Copilot process and unit server outlive the test otherwise."""
    yield
    from dira.agents import acp, unit_http

    acp.close_all()
    unit_http.stop_all()


@pytest.fixture(autouse=True)
def no_real_cli(tmp_path_factory, monkeypatch):
    """`copilot`, `claude` and `codex` first on PATH that fail loudly: a test that forgets the
    fake cannot spend money. A fake's `install` prepends its own bin dir, so it still wins."""
    bindir = tmp_path_factory.getbasetemp() / "no-cli"
    bindir.mkdir(exist_ok=True)
    for name in CLIS:
        exe = bindir / name
        if not exe.exists():
            exe.write_text(GUARD.format(name=name))
            exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.delenv("DIRA_HOME", raising=False)
    monkeypatch.setattr("dira.agents.runner.RETRY_SLEEP_S", 0.0)


@pytest.fixture(scope="session")
def world(tmp_path_factory) -> Path:
    """A 256 px hue-coded GeoTIFF: 64 x 64 units of 4 px at 10 m, 16 cells."""
    from dira.demo import make_world

    return make_world(tmp_path_factory.mktemp("world") / "demo.tif", size=256)


def make_project_dir(project_dir: Path, world: Path, **project):
    from dira import config
    from dira.demo import write_project

    cfg = write_project(project_dir, world, labelers=LABELERS, max_iters=3, test=True)
    config.save(project_dir, project={"budget_usd": 5.0} | project, advanced=ADVANCED)
    return config.load(cfg.project_dir)


@pytest.fixture
def project_dir(tmp_path: Path, world: Path):
    return make_project_dir(tmp_path / "dira", world)


@pytest.fixture
def synthetic_project(project_dir):
    from dira import loop
    from dira.project import Project

    cfg = project_dir
    loop.create(cfg.run_root, cfg)
    return Project(cfg.run_root)
