# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The step after the judge: the stop check, then the next batch.

When the loop continues, out-of-fold disagreements become `mistake` tasks for the next iteration's
labelers (the model's most confident ones first, up to `similarity_uncertainty_split` of the
batch; none when `[ablation] mistakes` is off), the judge's explore tasks already hold their
slots, and the pipeline's sampler fills the batch (the most uncertain unlabeled units of every
predicted class by default). `next.json` records it all and the iteration advances."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dira import meta
from dira.project import Project
from dira.samplers.batch import next_batch
from dira.stop import stop_check
from dira.train import mistakes


def next(project: Project) -> dict:  # noqa: A001
    pipeline, k, t = project.pipeline, project.k, project.iteration
    it = project.it_dir()
    if not (it / "map_class.npy").exists():
        raise ValueError(f"iteration {t} has no map yet: run label, train and judge before next")
    out = stop_check(project)
    if out["stop"]:
        (it / "next.json").write_text(json.dumps(out, indent=1))
        return out
    mem = project.memory()
    a = project.ablation
    cap = int(round(float(k["similarity_uncertainty_split"]) * int(k["batch_size"])))
    if not a["mistakes"]:
        cap = 0
    st = mem.state()
    queued = mem.live_units(st)
    n_explore = sum(
        x.kind == "explore" and x.iteration == t + 1 for x in mem.tasks("open", "claimed", st=st)
    )
    labels = project.labels()
    mist = mistakes(pd.read_parquet(it / "oof.parquet"))
    mist = mist[~mist["unit"].isin(list(queued))].head(cap)
    last = labels.sort_values("iteration").drop_duplicates("unit", keep="last").set_index("unit")
    extra, classes = [], pipeline.classes
    for r in mist.to_dict("records"):
        u = int(r["unit"])
        reason = str(last.loc[u, "reason"]) if u in last.index and a["history"] else None
        extra.append(
            {
                "label": classes[int(r["label"])],
                "model": classes[int(r["predicted"])],  # out of fold; `predicted` is the map
                "oof_confidence": round(float(r["confidence"]), 3),
                "labeler_reason": reason,
            }
        )
    mistake_units = [int(u) for u in mist["unit"]]
    mistake_ids = meta.post_tasks(project, mem, mistake_units, "mistake", extra)
    nb = next_batch(project, labels, queued | set(mistake_units), n_explore + len(mistake_ids))
    kind = str(getattr(pipeline.sampler, "kind", "uncertain"))  # what the fill's task records say
    tasks = {
        "mistake": mistake_ids,
        "uncertain": meta.post_tasks(project, mem, nb.uncertain, kind),
    }
    picked = nb.map_class[np.array(nb.uncertain, dtype=int)]
    out |= {
        "n_mistakes": len(mistake_ids),
        "new_cells": nb.new_cells,
        "uncertain": nb.uncertain,
        "n_explore": n_explore,  # the judge's explore tasks already open for the next iteration
        "min_sep_m": nb.min_sep_m,
        "uncertain_by_class": {
            pipeline.classes[c]: int(n) for c, n in zip(*np.unique(picked, return_counts=True))
        },
        "next_sites": sorted(set(mistake_units) | set(nb.sites)),
        "tasks": tasks,
    }
    (it / "next.json").write_text(json.dumps(out, indent=1))
    project.meta["iteration"] = t + 1
    project.save()
    return out
