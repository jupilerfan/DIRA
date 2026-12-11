# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import textwrap

from dira import check, config, loop, read, sample
from dira.label import picks_of
from dira.run import Run
from tests.fixtures import labeler_read

PIPELINE = textwrap.dedent(
    """
    import json, os
    import numpy as np
    from dira import Dataset, Pipeline, Sampler
    from dira.samplers import random_picks
    from tests.fixtures.parts import region_of

    LOG = os.environ["BIG_LOG"]


    class Big(Dataset):
        description = "A 30 km region at 1 m, served from overviews."
        bands = {"r": "red", "g": "green", "b": "blue"}
        color = ("r", "g", "b")
        crs = "EPSG:32618"
        bounds = (400000.0, 4270000.0, 430000.0, 4300000.0)

        def read(self, box, bands=None, dates=None, *, width=None, height=None):
            if (width is None) != (height is None):
                raise ValueError("give both width and height")
            west, south, east, north = box.bounds
            width_m = east-west
            n = width or max(1, round(width_m))  # 1 m pixels
            h = height or max(1, round(north-south))
            if n > 2048:
                raise ValueError(f"a native read {n} px wide")
            with open(LOG, "a") as f:
                f.write(json.dumps({"width_m": width_m, "px": width}) + "\\n")
            return np.ones((1, len(bands or self.bands), h, n), np.float32), [""]


    class Anywhere(Sampler):
        def pick(self, ctx, n):
            return random_picks(ctx, n) if ctx.predicted_probs is None else []


    def build(cfg):
        return Pipeline(
            name=cfg.name, classes=["a", "b"], datasets=[Big()], samplers=[Anywhere()], unit_m=1.0,
            region=region_of(Big),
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
    out = sample.sample(p)
    assert out["picks"] == 4 and out["by_sampler"] == {"Anywhere": 4}
    assert len(reads(log)) <= 8 and all(r["width_m"] == 1.0 for r in reads(log))
    log.unlink()
    pick = picks_of(p)[0]
    assert pick.buffer == 10.0
    tool = labeler_read(p, pick)
    out = tool(lon=pick.lon, lat=pick.lat, buffer=2500)
    assert isinstance(out, list) and "5000 x 5000 m" in out[0]
    assert "Your pick (red square) is at x 224, y 224." in out[0]
    assert [r["px"] for r in reads(log)] == [read.OUT_PX]
