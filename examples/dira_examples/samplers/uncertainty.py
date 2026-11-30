# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np

from dira import Sampler
from dira.samplers import Pick, SampleContext, open_rows, random_picks, scores


class UncertaintySampler(Sampler):
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        if ctx.predicted_probs is None:
            return random_picks(ctx, n)
        rows = open_rows(ctx)
        if not len(rows):
            return []
        unc, _ = scores(ctx, rows)
        return [Pick(*ctx.places[r]) for r in rows[np.argsort(-unc, kind="stable")][: 2 * n]]
