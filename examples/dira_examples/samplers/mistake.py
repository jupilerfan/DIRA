# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The mistake sampler: out-of-fold disagreements as reviews (`meta["review"]`) for the next
iteration's labelers, the model's most confident first, up to `similarity_uncertainty_split` of
the batch; none when `[ablation] mistakes` is off."""

from __future__ import annotations

import pandas as pd

from dira import Sampler
from dira.samplers import Pick, SampleContext
from dira.train import mistakes


class MistakeSampler(Sampler):
    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        p = ctx.project
        if p is None or not len(ctx.labels):
            return []
        a, k, classes = p.ablation, p.k, p.pipeline.classes
        oof = p.it_dir() / "oof.parquet"
        if not a["mistakes"] or not oof.exists():
            return []
        cap = int(round(float(k["similarity_uncertainty_split"]) * int(k["batch_size"])))
        mist = mistakes(pd.read_parquet(oof))
        mist = mist[~mist["unit"].isin(sorted(p.memory().live_units()))].head(cap)
        last = ctx.labels.sort_values("iteration").drop_duplicates("unit", keep="last")
        last = last.set_index("unit")
        out = []
        for r in mist.to_dict("records"):
            u = int(r["unit"])
            reason = str(last.loc[u, "reason"]) if u in last.index and a["history"] else None
            meta = {
                "review": True,
                "label": classes[int(r["label"])],
                "model": classes[int(r["predicted"])],  # out of fold; `predicted` is the map
                "oof_confidence": round(float(r["confidence"]), 3),
                "labeler_reason": reason,
            }
            out.append(Pick(u, meta=meta))
        return out
