# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The project checks, with only the standard library, so they run the same on every OS.

Run `uv run python tools/checks.py verify` before handing over changes; the Makefile targets
call this file. Each check stops at the first failing command and exits with its status.
"""

import argparse
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "dira"
CHECK_PATHS = [PACKAGE, "tests", "e2e", "examples", "scripts", "tools"]
UV_RUN = ["uv", "run"]
HEADER = "Copyright (c) Microsoft Corporation"
REQUIREMENTS = [
    "uv",
    "export",
    "--frozen",
    "--no-dev",
    "--no-hashes",
    "--format",
    "requirements-txt",
]
NOTICES = [*UV_RUN, "python", "scripts/third_party_notices.py"]
# uv.lock may only resolve packages from public PyPI, apart from the project itself
PYPI_SOURCES = ({"registry": "https://pypi.org/simple"}, {"editable": "."}, {"virtual": "."})
PYPI_FILES = "https://files.pythonhosted.org/packages/"


def run(*commands: Sequence[str]) -> int:
    """Run commands in order from the project root; return the first nonzero exit status."""
    for command in commands:
        print("+", " ".join(command), flush=True)
        if status := subprocess.run(list(command), cwd=ROOT).returncode:
            return status
    return 0


def output(command: Sequence[str]) -> str:
    print("+", " ".join(command), flush=True)
    return subprocess.run(
        list(command), cwd=ROOT, check=True, capture_output=True, encoding="utf-8"
    ).stdout


def fail(lines: list[str], message: str) -> int:
    for line in lines:
        print(line, file=sys.stderr)
    if lines:
        print(f"error: {message}", file=sys.stderr)
        return 1
    return 0


def check_lock(text: str) -> int:
    """Fail unless every package in the uv.lock text comes from public PyPI or is the project."""
    bad = []
    for package in tomllib.loads(text).get("package", []):
        name = package.get("name", "?")
        if (source := package.get("source")) not in PYPI_SOURCES:
            bad.append(f"uv.lock: {name}: source {source}")
        artifacts = [package["sdist"]] if "sdist" in package else []
        for artifact in artifacts + package.get("wheels", []):
            if not str(artifact.get("url", "")).startswith(PYPI_FILES):
                bad.append(f"uv.lock: {name}: file {artifact}")
    return fail(bad, "uv.lock must resolve from public PyPI only")


def check_headers() -> int:
    files = output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"])
    paths = [ROOT / f for f in files.splitlines() if (ROOT / f).exists()]
    bad = [str(p.relative_to(ROOT)) for p in paths if HEADER not in p.read_text(encoding="utf-8")]
    return fail(bad, "these files lack the license header")


def check_generated() -> int:
    bad = []
    for command, name in ((REQUIREMENTS, "requirements.txt"), (NOTICES, "THIRD_PARTY_NOTICES.md")):
        if output(command) != (ROOT / name).read_text(encoding="utf-8"):
            bad.append(f"{name} is out of date")
    return fail(bad, "run `make requirements` (or tools/checks.py requirements)")


def lint() -> int:
    """check style, license headers, and that uv.lock, requirements.txt and notices agree"""
    return (
        run(
            [*UV_RUN, "ruff", "check", *CHECK_PATHS],
            [*UV_RUN, "ruff", "format", "--check", *CHECK_PATHS],
        )
        or check_lock((ROOT / "uv.lock").read_text(encoding="utf-8"))
        or check_headers()
        or check_generated()
    )


def requirements() -> int:
    """write requirements.txt and THIRD_PARTY_NOTICES.md from uv.lock"""
    (ROOT / "requirements.txt").write_text(output(REQUIREMENTS), encoding="utf-8")
    (ROOT / "THIRD_PARTY_NOTICES.md").write_text(output(NOTICES), encoding="utf-8")
    return 0


def format_() -> int:
    """apply safe formatting fixes"""
    return run(
        [*UV_RUN, "ruff", "check", "--fix", *CHECK_PATHS],
        [*UV_RUN, "ruff", "format", *CHECK_PATHS],
    )


def typecheck() -> int:
    """check types in the package and tests"""
    return run([*UV_RUN, "ty", "check", *CHECK_PATHS])


def test() -> int:
    """run tests without skipping entire features"""
    return run([*UV_RUN, "pytest"])


def security() -> int:
    """check source code and installed dependencies for known security issues"""
    if status := run([*UV_RUN, "bandit", "-q", "-c", "pyproject.toml", "-r", PACKAGE]):
        return status
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    export = ["uv", "export", "--frozen", "--no-emit-project", "--format", "requirements-txt"]
    audit = [*UV_RUN, "pip-audit", "--strict", "--require-hashes", "--disable-pip"]
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        reqs = str(Path(tmp) / "requirements.txt")
        return run([*export, "--quiet", "--output-file", reqs], [*audit, "-r", reqs])


def verify() -> int:
    """run all checks before handing over changes"""
    return lint() or typecheck() or test() or security()


CHECKS = {
    "lint": lint,
    "requirements": requirements,
    "format": format_,
    "typecheck": typecheck,
    "test": test,
    "security": security,
    "verify": verify,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/checks.py", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="check", required=True, metavar="check")
    for name, check in CHECKS.items():
        commands.add_parser(name, help=check.__doc__)
    return CHECKS[parser.parse_args(argv).check]()


if __name__ == "__main__":
    sys.exit(main())
