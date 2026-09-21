# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fan out headless jobs in parallel with resume and a budget kill switch (`budget_usd=None`:
no budget; jobs whose CLI reports no price count as free)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from dira.agents.runner import Job, Result


def fan_out(
    jobs: list[Job],
    *,
    run: Callable[[Job], Result],
    workers: int = 8,
    budget_usd: float | None = None,
) -> dict[str, Result]:
    cancel = threading.Event()
    spent = 0.0
    out: dict[str, Result] = {}

    def one(job: Job) -> Result:
        if cancel.is_set():
            return Result(ok=False, data=None, note="budget: cancelled before start")
        return run(job)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            res = f.result()
            out[futs[f].run_dir.name] = res
            spent += res.cost_usd or 0.0
            if budget_usd is not None and spent >= budget_usd:
                cancel.set()
    return out
