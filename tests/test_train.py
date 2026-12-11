# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest
import rasterio

from dira import Trainer, domain, export, loop
from dira import labels as lab
from dira.run import Run
from dira.train import train
from tests.fixtures.parts import UnitMeans
from tests.fixtures.synthetic_run import label_rows, make_project_dir
from tests.fixtures.world import make_world


def put(p, places, codes, iteration=0):
    lab.save(p.root / lab.FILE, label_rows(places, codes, p.pipeline.classes, iteration))


class Short:
    def predict_proba(self, F):
        return np.ones((len(F), 1))


class Watch(Trainer):
    def __init__(self):
        self.seen = []

    def fit(self, labels, encoder):
        self.seen.append((labels, encoder))
        return Short()


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("big") / "world.tif", size=640)


def test_an_iteration_maps_and_exports_the_encoders_windows_and_encodes_each_once(
    tmp_path, big, monkeypatch
):
    cfg = make_project_dir(tmp_path / "dira", big, unit_m=2.5)
    loop.create(cfg.run_root, cfg)
    p = Run(cfg.run_root)
    enc = p.pipeline.encoder
    assert isinstance(enc, UnitMeans)
    lay = p.layout
    chosen = lay.windows()[:2]
    monkeypatch.setattr(enc, "windows", lambda t, rng: chosen)
    put(p, lay.places([0, 5, lay.width * 600 + 600]), [0, 1, 1])
    out = train(p)
    assert out["windows"] == 2 and out["pixels"] == 2 * 256 * 256 and out["n_labels"] == 3
    rows, cols = np.divmod(p.current_map(0).pixels, lay.width)
    assert rows.max() < 256 and cols.max() < 512
    at_labels = [(0, 0, 1, 1), (0, 5, 1, 1), (600, 600, 1, 1)]
    assert enc.calls == [*chosen, *at_labels]
    assert len(list((p.root / "features").glob("*.npy"))) == 2
    p.meta["iteration"] = 1
    train(p)
    assert enc.calls[2:] == 2 * at_labels and domain.changed(p.it_dir(0), p.it_dir(1)) == 0.0
    with rasterio.open(export.export(p, 0)["map"]) as src:
        code = src.read(1)
        assert src.shape == (640, 640) and src.transform == lay.transform
    assert (code[:256, :512] < 4).all() and (code[256:] == 255).all()
    assert (code[:, 512:] == 255).all()
    with rasterio.open(export.export(p, 0, full=True)["map"]) as src:
        assert (src.read(1) < 4).all() and src.tags()["full"] == "True"


def test_only_the_region_is_mapped(tmp_path, big):
    from dira import Box
    from dira.export import full_map

    with rasterio.open(big) as src:
        west, _, _, north = src.bounds
        box = (west, north - 300 * 2.5, west + 300 * 2.5, north)
        region = Box(src.crs, box).as_dict()
    cfg = make_project_dir(tmp_path / "dira", big, unit_m=2.5, region=region)
    loop.create(cfg.run_root, cfg)
    p = Run(cfg.run_root)
    lay = p.layout
    r0, c0, r1, c1 = p.span
    assert (r0, c0, r1, c1) == (0, 0, 300, 300)
    put(p, lay.places([0, lay.width * 600 + 600]), [0, 1])
    out = train(p)
    assert out["windows"] == 4 and out["pixels"] == r1 * c1 and out["n_labels"] == 2
    rows, cols = np.divmod(p.current_map(0).pixels, lay.width)
    assert (rows.max(), cols.max()) == (r1 - 1, c1 - 1)
    with rasterio.open(full_map(p, 0, tmp_path / "map.tif")) as src:
        mapped = src.read(1) != src.nodata
    assert mapped[:r1, :c1].all() and mapped.sum() == r1 * c1


def test_the_trainer_gets_the_labeled_rows_and_must_give_one_column_per_class(synthetic_run):
    p = synthetic_run
    p.pipeline.trainer = watch = Watch()
    classes, k = p.pipeline.classes, len(p.pipeline.classes)
    places = p.layout.places([0, 650, 1300])
    new = label_rows(places, [0, 1, 2], classes, iteration=1)
    old = label_rows(places[:1], [k - 1], classes, iteration=0)
    old["geometry"] = [old["geometry"][0].buffer(0.0003)]
    note = old.assign(label=None, note="water looks dark here", id="j0_00/d2")
    lab.save(p.root / lab.FILE, pd.concat([new, old, note], ignore_index=True))
    with pytest.raises(ValueError, match=rf"shape \(\d+, 1\).*one column for each class.*\({k}\)"):
        train(p)
    df, enc = watch.seen[0]
    assert enc is p.pipeline.encoder
    assert {"geometry", "label", "code", "note", "attributes", "job", "iteration"} <= set(df)
    assert list(df["label"]) == [classes[k - 1], *classes[:3]]
    assert list(df["code"]) == [k - 1, 0, 1, 2] and list(df["iteration"]) == [0, 1, 1, 1]
    assert [g.geom_type for g in df["geometry"]] == ["Polygon", "Point", "Point", "Point"]
    assert not (p.it_dir(0) / domain.PROBS).exists()


@pytest.mark.parametrize("kind", ["projected", "rotated", "wrapped"])
def test_training_and_full_export_mask_pixel_centres(synthetic_run, tmp_path, kind):
    from rasterio import Affine
    from rasterio.warp import transform, transform_bounds

    from dira import Box, Encoder, Layout
    from dira.export import full_map

    if kind == "wrapped":
        layout = Layout("EPSG:4326", Affine(360 / 4096, 0, -180, 0, -0.5, 2), 8, 4096)
        bounds = (150, -1, 210, 1)
        region_crs = "EPSG:3832"
    elif kind == "rotated":
        layout = Layout("EPSG:32618", Affine(10, 10, 400000, 10, -10, 4301000), 100, 100)
        bounds = (400200, 4300200, 400800, 4300800)
        region_crs = layout.crs
    else:
        layout = Layout("EPSG:5070", Affine(50, 0, 147595, 0, -50, 2059675), 100, 100)
        bounds = (148595, 2055675, 151595, 2058675)
        region_crs = "EPSG:32615"

    class Pixels(Encoder):
        def encode(self, row0, col0, rows, cols):
            return np.ones((rows * cols, 1), dtype=np.float32)

    enc = Pixels()
    enc.layout = layout
    p = synthetic_run
    p.pipeline.encoder = enc
    p.pipeline.region = Box(region_crs, transform_bounds(layout.crs, region_crs, *bounds))
    put(p, layout.places([0]), [0])
    rows, cols = np.indices((layout.height, layout.width))
    xs, ys = layout.transform * (cols.ravel() + 0.5, rows.ravel() + 0.5)
    xs, ys = transform(layout.crs, p.pipeline.region.crs, xs.tolist(), ys.tolist())
    west, south, east, north = p.pipeline.region.bounds
    expected = (
        (np.asarray(xs) >= west)
        & (np.asarray(xs) <= east)
        & (np.asarray(ys) >= south)
        & (np.asarray(ys) <= north)
    )
    assert 0 < expected.sum() < layout.height * layout.width
    result = train(p)
    assert result["pixels"] == expected.sum()
    assert np.array_equal(p.current_map().pixels, np.flatnonzero(expected))
    with rasterio.open(full_map(p, 0, tmp_path / "map.tif")) as src:
        assert np.array_equal((src.read(1) != src.nodata).ravel(), expected)
