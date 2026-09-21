# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Cross-process start throttle for jobs that share an account-wide rate limit.

Copilot's GitHub MCP `web_search` allows 20 calls per minute per account, shared by every arm
and process on the machine. `acquire` blocks until fewer than `per_minute` starts happened in the
last `window` seconds, recorded in one lock-protected file so parallel runs coordinate.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("DIRA_THROTTLE_DIR", Path.home() / ".cache" / "dira"))


def acquire(name: str, per_minute: int, window: float = 60.0, path: Path | None = None) -> float:
    """Reserve one start; returns the seconds waited."""
    root = path or DEFAULT_PATH
    root.mkdir(parents=True, exist_ok=True)
    slot = root / f"{name}.json"
    waited = 0.0
    while True:
        with slot.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                stamps = json.loads(f.read() or "[]")
            except json.JSONDecodeError:
                stamps = []
            now = time.time()
            stamps = [t for t in stamps if now - t < window]
            if len(stamps) < per_minute:
                stamps.append(now)
                f.seek(0)
                f.truncate()
                f.write(json.dumps(stamps))
                return round(waited, 2)
            sleep = max(0.05, window - (now - min(stamps)))
        time.sleep(sleep)
        waited += sleep
