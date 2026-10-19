# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The coding CLIs that run sub-agent jobs: one adapter each, detected on PATH."""

from __future__ import annotations

import functools
import shutil

from dira.agents.runners.base import Runner
from dira.agents.runners.claude import ClaudeRunner
from dira.agents.runners.codex import CodexRunner
from dira.agents.runners.copilot import CopilotRunner

REGISTRY: dict[str, type[Runner]] = {
    "copilot": CopilotRunner,
    "claude": ClaudeRunner,
    "codex": CodexRunner,
}
ORDER = tuple(REGISTRY)


def get(name: str) -> Runner:
    if name not in REGISTRY:
        raise ValueError(f"unknown runner {name!r}; one of {', '.join(ORDER)}")
    return REGISTRY[name]()


@functools.lru_cache(maxsize=1)
def _detect() -> tuple[dict, ...]:
    found = []
    for name in ORDER:
        r = REGISTRY[name]()
        path = shutil.which(r.exe)
        version = r.available() if path else None
        if version is None:  # absent, or unable to print a version: not usable
            continue
        found.append(
            {"name": name, "path": path, "version": version, "default_model": r.default_model}
        )
    return tuple(found)


def detect() -> list[dict]:
    """The installed CLIs in preference order, with versions and default models."""
    return [dict(d) for d in _detect()]


def reset() -> None:
    _detect.cache_clear()


def default_name() -> str:
    found = detect()
    return found[0]["name"] if found else ORDER[0]
