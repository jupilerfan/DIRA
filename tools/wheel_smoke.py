# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Build the wheel, install it into a fresh environment, and check that the installed `dira` runs.

Run `uv run python tools/wheel_smoke.py`. Everything goes under .cache/wheel-smoke/, which is
deleted first. The commands run from an empty folder with PYTHONPATH and the user's DIRA
settings out of the way, and the check fails if `dira` imports from anywhere but the new
environment. Only `--help` runs, so no coding CLI starts.

uv's own variables pass through, so an absolute UV_FIND_LINKS with UV_OFFLINE=1 installs from a
local wheelhouse instead of PyPI.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache" / "wheel-smoke"
UV = ["uv", "--no-config"]  # ignore this project's settings: a user's install has none
# the console script's modules and the compiled geospatial wheels every OS needs
IMPORTS = "dira, dira.cli, dira.mcp_server, numpy, pyproj, rasterio, shapely"
LEAKS = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "VIRTUAL_ENV")


def run(*command: object, cwd: Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, env=env, check=True)


def smoke() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    dist, venv, cwd, home = WORK / "dist", WORK / "venv", WORK / "cwd", WORK / "home"
    cwd.mkdir(parents=True)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    exe = ".exe" if os.name == "nt" else ""
    python, dira = scripts / f"python{exe}", scripts / f"dira{exe}"

    run(*UV, "build", "--wheel", "--out-dir", dist, ROOT, cwd=cwd)
    (wheel,) = dist.glob("*.whl")
    run(*UV, "venv", "--python", sys.executable, venv, cwd=cwd)
    run(*UV, "pip", "install", "--python", python, wheel, cwd=cwd)

    # without PYTHONPATH and with DIRA's settings and cache in `home`; children write UTF-8
    env = {k: v for k, v in os.environ.items() if k.upper() not in LEAKS}
    env.update(
        XDG_CONFIG_HOME=str(home / "config"),
        DIRA_CACHE=str(home / "cache"),
        DIRA_HOME=str(home / "dira"),
        PYTHONUTF8="1",
    )
    found = subprocess.run(
        [str(python), "-c", f"import {IMPORTS}; print(dira.__file__)"],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout
    if not Path(found.strip()).resolve().is_relative_to(venv.resolve()):
        raise SystemExit(f"error: dira imported from outside {venv}: {found.strip()}")

    run(dira, "--help", cwd=cwd, env=env)
    run(dira, "serve", "--help", cwd=cwd, env=env)
    print(f"ok: {wheel.name} installs and runs outside the checkout")


if __name__ == "__main__":
    smoke()
