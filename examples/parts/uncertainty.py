# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from dataclasses import replace
from itertools import zip_longest

import numpy as np

from dira import Sampler
from dira.samplers import Pick, SampleContext, open_rows, random_picks, scores


class UncertaintySampler(Sampler):
    def __init__(self, hint: str = "", min_sep_units: float = 14):
        self.hint = hint
        self.min_sep_units = min_sep_units

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        return [replace(p, hint=self.hint) for p in self._pick(ctx, n)]

    def _pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        if ctx.predicted_probs is None:
            return random_picks(ctx, n)
        rows = open_rows(ctx)
        if not len(rows):
            return []
        unc, cls = scores(ctx, rows)
        lonlat = np.asarray(ctx.places[rows], dtype=np.float64)
        xy = lonlat * [111_320 * np.cos(np.radians(lonlat[:, 1].mean())), 110_540]
        sep = self.min_sep_units * ctx.unit_m
        quota = -(-2 * n // len(np.unique(cls)))
        per: dict[int, list[int]] = {int(c): [] for c in np.unique(cls)}
        kept: list[int] = []
        for i in np.argsort(-unc, kind="stable"):
            mine = per[int(cls[i])]
            if len(mine) < quota and (not kept or np.hypot(*(xy[kept] - xy[i]).T).min() >= sep):
                mine.append(i)
                kept.append(i)
                if len(kept) == 2 * n:
                    break
        order = [i for group in zip_longest(*per.values()) for i in group if i is not None]
        return [Pick(*ctx.places[rows[i]]) for i in order]
