# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The judge as a sampler: on the iteration that closes an epoch, the review in `dira.judge`
runs and its tasks become area picks, each a quadtree path with the task in `meta["hint"]`."""

from __future__ import annotations

from dira import Sampler
from dira.judge import picks
from dira.samplers import Pick, SampleContext


class JudgeSampler(Sampler):
    judge = True  # the run reviews its map with this sampler once per epoch

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        return [] if ctx.project is None else picks(ctx.project, n)
