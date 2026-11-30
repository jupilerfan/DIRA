# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np

from dira import Sampler
from dira.samplers import Pick, SampleContext, scores


class DisagreementSampler(Sampler):
    def __init__(self, share: float = 0.5):
        self.share = float(share)

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        df = ctx.labels
        if not len(df) or ctx.predicted_probs is None:
            return []
        df = df[[g.geom_type == "Point" for g in df["geometry"]]]
        key = ["lon", "lat"]
        newest = df.drop_duplicates(key, keep="last")
        newest = newest[newest["row"] >= 0]
        once = df.groupby(key).size()
        newest = newest[once.loc[list(zip(newest["lon"], newest["lat"]))].to_numpy() == 1]
        rows = newest["row"].to_numpy(np.int64)
        if not len(rows):
            return []
        unc, cls = scores(ctx, rows)
        disagrees = np.isfinite(unc) & (cls != newest["code"].to_numpy())
        conf = np.where(disagrees, 1.0 - unc, -1.0)
        order = np.argsort(-conf)[: int(disagrees.sum())]
        cap = int(round(self.share * n))
        hint = "The map disagrees with this place's label: look again and label what you see."
        lon, lat = newest["lon"].to_numpy(), newest["lat"].to_numpy()
        return [Pick(float(lon[i]), float(lat[i]), hint=hint) for i in order[:cap]]
