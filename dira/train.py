# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import pickle  # nosec B403
from typing import cast

import numpy as np

from dira import domain
from dira import labels as lab
from dira.core import Encoder, Trainer
from dira.layout import overlaps
from dira.run import Run

MODEL = "model.pkl"
SUMMARY = "train.json"


def empty_map(run: Run) -> dict:
    it = run.it_dir()
    k = len(run.pipeline.classes)
    z = np.zeros(0)
    domain.save(it, z.astype(np.int64), z.astype(np.int16), z, np.zeros((0, k)))
    return summarize(run, 0, np.full(1, -1), np.full(1, np.nan), 0, {})


def windows_of(run: Run) -> list[tuple[int, int, int, int]]:
    encoder = cast(Encoder, run.pipeline.encoder)
    allowed = set(run.layout.windows())
    picked = encoder.windows(run.iteration, run.rng(5))
    got = [(int(a), int(b), int(c), int(d)) for a, b, c, d in picked]
    bad = [w for w in got if w not in allowed]
    if bad:
        raise ValueError(f"{type(encoder).__name__}.windows gave {bad[0]}, not a layout window")
    span = run.span
    return [w for w in dict.fromkeys(got) if overlaps(span, w)]


def train(run: Run) -> dict:
    pipeline, k = run.pipeline, len(run.pipeline.classes)
    df = lab.labeled(run.labels(), pipeline.classes)
    if len(df) == 0:
        return empty_map(run)
    it = run.it_dir()
    windows = windows_of(run)
    for i, w in enumerate(windows):
        run.progress(mapped=[i, len(windows)], map_windows=len(windows))
        domain.encode_window(run.root, pipeline.encoder, w)
    model = cast(Trainer, pipeline.trainer).fit(df, cast(Encoder, pipeline.encoder))
    (it / MODEL).write_bytes(pickle.dumps(model))
    pix, probs = [np.zeros(0, dtype=np.int64)], [np.zeros((0, k), dtype=np.float16)]
    for w in windows:
        px, F = domain.window_features(run.root, pipeline.encoder, w)
        keep = run.layout.in_region(pipeline.region, px)
        px, F = px[keep], F[keep]
        P = np.asarray(model.predict_proba(F)) if len(F) else np.zeros((0, k))
        if P.shape != (len(F), k):
            raise ValueError(
                f"predict_proba gave shape {P.shape} for {len(F)} pixels: give one column for "
                f"each class, in Pipeline.classes order ({k})"
            )
        pix.append(px)
        probs.append(P.astype(np.float16))
        del F
    pixels, P = np.concatenate(pix), np.concatenate(probs)
    run.progress(mapped=[len(windows), len(windows)], map_windows=len(windows))
    order = np.argsort(pixels, kind="stable")
    pixels, P = pixels[order], P[order]
    map_class = P.argmax(1).astype(np.int16)
    unc = (1.0 - P.max(1).astype(np.float32)).astype(np.float32)
    domain.save(it, pixels, map_class, unc, P)
    extra = {"windows": len(windows), "pixels": int(len(pixels))}
    return summarize(run, len(df), map_class, unc, len(pixels), extra)


def summarize(run: Run, n_labels: int, map_class, unc, n_valid: int, extra: dict) -> dict:
    t, classes = run.iteration, run.pipeline.classes
    prev = domain.changed(run.it_dir(t - 1), run.it_dir(t)) if t > 0 else None
    summary = {
        "iteration": t,
        "n_labels": int(n_labels),
        "changed": None if prev is None else round(prev, 4),
        "mean_uncertainty": None if n_valid == 0 else round(float(np.nanmean(unc)), 4),
        "class_shares": {
            c: round(float((map_class == i).sum() / max(n_valid, 1)), 4)
            for i, c in enumerate(classes)
        },
    } | extra
    (run.it_dir() / SUMMARY).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
