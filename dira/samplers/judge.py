# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The judge as a sampler: on the iteration that closes an epoch, the review in `dira.judge`
runs and its tasks become `explore` picks, each a sub-region with a hint."""

from __future__ import annotations

import numpy as np

from dira.judge import due, judge
from dira.quadtree import parse
from dira.samplers import Pick, SampleContext


class JudgeSampler:
    kind = "explore"

    def pick(self, ctx: SampleContext, candidates: np.ndarray, n: int) -> list[Pick]:
        p = ctx.project
        if p is None or not due(p):
            return []
        out = []
        review = judge(p)
        ds = p.pipeline.dataset
        panels = [m["path"] for m in review.get("panels_meta") or []]
        for task in review["tasks"][:n]:
            text = " ".join(str(task.get("task", "")).split())
            if not text:
                continue
            path = str(task.get("path") or "").strip()
            try:
                parse(path)
            except ValueError:  # the VLM's path, not a programmer's: fall back to the region
                path = ""
            if len(parse(path)) < ds.min_zoom:  # no view is that wide: a panel's
                path = panels[len(out) % len(panels)] if panels else path
            out.append(
                Pick("explore", path=path, hint=text, creator="judge", meta={"view": path or None})
            )
        return out
