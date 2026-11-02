# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The mistake sampler: labeled units where the map disagrees with the label, the map's most
confident first, as plain label tasks. The labeler sees the unit's earlier labels and decides
again from the imagery. A unit is sent back once: units labeled twice are left alone."""

from __future__ import annotations

import numpy as np

from dira import Sampler
from dira.samplers import Pick, SampleContext, scores


class MistakeSampler(Sampler):
    def __init__(self, share: float = 0.5):
        self.share = float(share)  # at most this share of the batch

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        df = ctx.labels
        if not len(df):
            return []
        newest = df[~df["dropped"]].sort_values("iteration").drop_duplicates("unit", keep="last")
        newest = newest[newest["label"] >= 0]
        once = df["unit"].value_counts()
        newest = newest[newest["unit"].map(once).eq(1)]
        units = newest["unit"].to_numpy(np.int64)
        if not len(units):
            return []
        unc, cls = scores(ctx, units)
        wrong = np.isfinite(unc) & (cls != newest["label"].to_numpy())
        conf = np.where(wrong, 1.0 - unc, -1.0)
        order = np.argsort(-conf)[: int(wrong.sum())]
        cap = int(round(self.share * n))
        hint = "The map disagrees with this unit's label: look again and label what you see."
        return [Pick(int(u), hint=hint) for u in units[order][:cap]]
