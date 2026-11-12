# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A plain Dataset over a 30 km region at 1 m: no grid, no tiles, no imagery scan. The run
starts with a few one-pixel reads, and a labeler sees a 5 km view at 448 px."""

import textwrap

from dira import check, config, loop, read, sample
from dira.run import Run

PIPELINE = textwrap.dedent(
    """
    import json, os
    import numpy as np
    from dira import Dataset, Pipeline, Sampler
    from dira.samplers import random_picks

    LOG = os.environ["BIG_LOG"]


    class Big(Dataset):
        description = "A 30 km region at 1 m, served from overviews."
        bands = {"r": "red", "g": "green", "b": "blue"}
        true_color = ("r", "g", "b")
        crs = "EPSG:32618"
        bounds = (400000.0, 4270000.0, 430000.0, 4300000.0)

        def read(self, lon, lat, width_m, bands=None, time_indices=None, px=None):
            n = px or max(1, round(width_m))  # 1 m pixels
            if n > 2048:
                raise ValueError(f"a native read {n} px wide")
            with open(LOG, "a") as f:
                f.write(json.dumps({"width_m": width_m, "px": px}) + "\\n")
            return np.ones((1, len(bands or self.bands), n, n), np.float32)


    class Anywhere(Sampler):
        def pick(self, ctx, n):
            return random_picks(ctx, n) if ctx.predicted_probs is None else []


    def build(cfg):
        return Pipeline(
            name=cfg.name, classes=["a", "b"], datasets=[Big()], samplers=[Anywhere()], unit_m=1.0
        )
    """
)


def reads(log) -> list[dict]:
    import json

    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def test_a_large_region_starts_without_a_scan_and_shows_wide_views(tmp_path, monkeypatch):
    log = tmp_path / "reads.jsonl"
    monkeypatch.setenv("BIG_LOG", str(log))
    home = tmp_path / "dira"
    config.save(home, project={"name": "big", "imagery": ["big"], "classes": ["a", "b"]})
    config.save(home, project={"labelers": 4})
    cfg = config.load(home)
    cfg.pipeline_path.write_text(PIPELINE)
    assert check.check(cfg)["ok"]
    log.unlink()
    loop.create(cfg.run_root, cfg)
    p = Run(cfg.run_root)
    first = sample.first(p)  # random_picks: random places with imagery
    assert len(first["sites"]) == 4
    # one read of the 1 m square per place when drawn, one when the batch is filled
    assert len(reads(log)) <= 8 and all(r["width_m"] == 1.0 for r in reads(log))
    log.unlink()
    lon, lat = first["sites"][0]
    tool = read.tools(p.pipeline.datasets, p.pipeline.unit_m, (lon, lat))["read"]
    out = tool(lon=lon, lat=lat, buffer=2500)  # 5 km across, 5000 native pixels
    assert isinstance(out, list) and "5000 m across" in out[0]
    assert [r["px"] for r in reads(log)] == [read.OUT_PX]
