# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
from pathlib import Path

from dira import Pick, SampleContext, Sampler


class Sites(Sampler):
    def __init__(self, path: Path | str):
        features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
        self.picks = []
        for f in features:
            lon, lat = f["geometry"]["coordinates"][:2]
            props = f["properties"]
            self.picks.append(Pick(lon, lat, props.get("buffer_m"), props.get("hint") or ""))

    def pick(self, ctx: SampleContext, n: int) -> list[Pick]:
        return [] if len(ctx.labels) else self.picks
