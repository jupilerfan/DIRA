# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Print the CI job matrix for this event as a GitHub Actions output line.

macOS runners are scarce, so a PR runs macOS only when it changes something that can break there
while Linux passes, or carries the `ci:macos` label. Pushes to minimal-dira add one macOS job;
pushes to main, the weekly schedule and manual runs check every OS on every supported Python.
"""

from __future__ import annotations

import json
import os
import subprocess

PYTHONS = ["3.12", "3.13", "3.14"]
FAST = ["ubuntu-latest", "windows-latest"]
MACOS = "macos-latest"
# Packaging, CI and the OS-specific process and lock code
MACOS_PATHS = (
    "pyproject.toml",
    "uv.lock",
    ".github/workflows/",
    "tools/",
    "dira/proc.py",
    "dira/runctl.py",
    "dira/agents/runner.py",
)


def jobs(event: str, ref: str, changed: list[str], label: bool) -> list[dict[str, str]]:
    if event == "pull_request":
        mac = label or any(path.startswith(MACOS_PATHS) for path in changed)
        oses = FAST + [MACOS] if mac else FAST
        return [{"os": o, "python": PYTHONS[0]} for o in oses]
    full = [{"os": o, "python": p} for o in FAST for p in PYTHONS]
    macs = PYTHONS[:1] if event == "push" and ref == "refs/heads/minimal-dira" else PYTHONS
    return full + [{"os": MACOS, "python": p} for p in macs]


def changed_files(cwd: str | None = None) -> list[str]:
    # A PR checkout is the merge commit, whose first parent is the base branch. -z keeps paths
    # unquoted, and --no-renames also lists a moved file's old path, so no watched path is lost
    diff = ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD"]
    out = subprocess.run(diff, cwd=cwd, check=True, capture_output=True, encoding="utf-8").stdout
    return [path for path in out.split("\0") if path]


if __name__ == "__main__":
    event = os.environ["GITHUB_EVENT_NAME"]
    changed = changed_files() if event == "pull_request" else []
    label = os.environ.get("MACOS_LABEL") == "true"
    include = jobs(event, os.environ["GITHUB_REF"], changed, label)
    print(f"matrix={json.dumps({'include': include})}")
