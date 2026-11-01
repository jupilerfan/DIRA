# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fan out headless jobs in parallel; a finished job is never rerun (`runner.cached_result`)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from dira.agents.runner import Job, Result


def fan_out(
    jobs: list[Job],
    *,
    run: Callable[[Job], Result],
    workers: int = 8,
) -> dict[str, Result]:
    out: dict[str, Result] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run, j): j for j in jobs}
        for f in as_completed(futs):
            out[futs[f].run_dir.name] = f.result()
    return out
