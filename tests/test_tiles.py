# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tiled mode: the demo world cut into four overlapping tiles reads, encodes and maps as the
single GeoTIFF does, and a run maps whole tiles, at most `max_tiles` of them."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio

from dira import check, config, domain, loop, quadtree, train
from dira.demo import write_project
from dira.encoders.pixels import PixelStatsEncoder
from dira.model import despeckle_3x3, despeckle_sparse
from dira.predict import load_bundle, predict_tiles, save_bundle
from dira.project import Project
from dira.raster import RasterDataset
from dira.tiles import FeatureStore, FolderTiles, TiledDataset, as_tiled, unit_boxes
from tests.fixtures.tiles import cut_world


@pytest.fixture
def tiles(tmp_path, world) -> str:
    return cut_world(world, tmp_path / "tiles")


def pair(world, tiles):
    return RasterDataset(world, 10.0), TiledDataset(FolderTiles(tiles), 10.0)


def test_tiled_grid_and_windows_match_the_raster(world, tiles):
    dense, tiled = pair(world, tiles)
    assert tiled.side == dense.side
    assert tuple(tiled.unit_transform) == pytest.approx(tuple(dense.unit_transform))
    side = int(dense.side)
    for u in (0, 31 * side + 31, 32 * side + 32, 31 * side + 32, side * side - 1):
        np.testing.assert_array_equal(
            tiled.read(*tiled.center(u), 70.0, None), dense.read(*dense.center(u), 70.0, None)
        )
    mid = tiled.center(32 * side + 32)
    assert tiled.read(*mid, 20 * tiled.unit_m, None, [0], 32).shape == (1, 3, 32, 32)
    np.testing.assert_array_equal(tiled.xy_of([5, 70]), dense.unit_xy[[5, 70]])


class SideBySide(PixelStatsEncoder):
    concurrent = True  # the store encodes its tiles on every core


@pytest.mark.parametrize("encoder", [PixelStatsEncoder, SideBySide])
def test_tiled_features_match_dense(world, tiles, tmp_path, encoder):
    dense, tiled = pair(world, tiles)
    F = PixelStatsEncoder(dense).encode_all()
    store = FeatureStore(tiled, encoder(tiled), tmp_path / "tiles")
    units = tiled.units_of_tiles(tiled.tile_ids())
    np.testing.assert_allclose(store[units], F[units], rtol=1e-5, atol=1e-5)
    assert store[int(units[7])].shape == (F.shape[1],)


def test_concurrent_cold_reads_of_a_tile_encode_it_once(world, tiles, tmp_path):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    class Slow(PixelStatsEncoder):
        calls = 0

        def encode_box(self, row0, col0, rows, cols):
            Slow.calls += 1
            time.sleep(0.2)  # the other reads arrive while this one encodes
            return super().encode_box(row0, col0, rows, cols)

    _, tiled = pair(world, tiles)
    store = FeatureStore(tiled, Slow(tiled), tmp_path / "cache")
    tile = tiled.tile_ids()[0]
    start = threading.Barrier(3)

    def read(_):
        start.wait()
        return store.tile(tile)

    with ThreadPoolExecutor(3) as pool:
        out = list(pool.map(read, range(3)))
    assert Slow.calls == 1
    for X in out[1:]:
        np.testing.assert_array_equal(X, out[0])
    assert not list((tmp_path / "cache").glob("*.part*"))


def test_feature_cache_follows_tile_versions(world, tmp_path):
    tiles = cut_world(world, tmp_path / "tiles", n=3)
    tiled = TiledDataset(FolderTiles(tiles), 10.0)
    store = FeatureStore(tiled, PixelStatsEncoder(tiled), tmp_path / "cache")
    ids = tiled.tile_ids()
    before = {t: store.path(t).name for t in ids}
    store.ensure(ids)
    tile = Path(tiles.replace("{id}", "r002_c000"))  # the top-left tile, rewritten brighter
    with rasterio.open(tile, "r+") as dst:
        dst.write(np.clip(dst.read().astype(int) + 40, 0, 255).astype(np.uint8))
    tiled.refresh(force=True)
    changed = {t for t in ids if store.path(t).name != before[t]}
    assert "r002_c000" in changed and "r000_c002" not in changed  # it and its neighbours only
    assert 0 < len(changed) < len(ids)


def test_a_capped_feature_cache_drops_the_tiles_read_longest_ago(world, tiles, tmp_path):
    import os

    _, tiled = pair(world, tiles)
    enc = PixelStatsEncoder(tiled)
    units = tiled.units_of_tiles(tiled.tile_ids())
    before = FeatureStore(tiled, enc, tmp_path / "free", cache=0)[units]
    big = max(f.stat().st_size for f in (tmp_path / "free").glob("*.npy"))
    cap = 3 * big
    store = FeatureStore(tiled, enc, tmp_path / "tiles", cache=0, max_bytes=cap)
    np.testing.assert_array_equal(store[units], before)
    files = sorted((tmp_path / "tiles").glob("*.npy"))
    assert 0 < sum(f.stat().st_size for f in files) <= cap  # trimmed as it wrote
    for i, f in enumerate(files):  # read in this order, the first longest ago
        os.utime(f, (1000 + i, 1000 + i))
    store.tile(files[0].name.split("-")[0])  # read again just now: kept
    assert store.trim(big) == files[0].stat().st_size
    assert [f.name for f in (tmp_path / "tiles").glob("*.npy")] == [files[0].name]
    np.testing.assert_array_equal(store[units], before)  # the rest encode again


def test_a_run_holds_its_disk_to_its_caps(tiles, tmp_path):
    cfg = write_project(tmp_path / "dira", tiles, test=True)
    config.save(cfg.project_dir, project={"cache_gb": 1e-9, "keep_maps": 2})
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    assert (p.k["cache_gb"], p.k["keep_maps"]) == (1e-9, 2)
    ds = as_tiled(p.pipeline.dataset)
    units = ds.units_of_tiles(ds.tile_ids())
    p.features()[units]
    assert not list((cfg.cache_dir / "tiles").glob("*.npy"))  # 1 byte holds no tile
    for t in range(4):
        domain.save(p.it_dir(t), units, np.zeros(len(units), np.int16), np.zeros(len(units)), [])
    p.tidy()
    assert [t for t, _ in p.mapped()] == [2, 3]
    assert not (p.it_dir(0) / domain.DOMAIN).exists() and domain.tiles(p.it_dir(0)) == []


def test_only_arrived_tiles_hold_units(world, tiles, tmp_path):
    _, full = pair(world, tiles)
    spec = full.grid_spec()
    held = tmp_path / "held.tif"
    # the bottom-right tile: planned, not arrived
    shutil.move(tiles.replace("{id}", "r000_c001"), held)
    ds = TiledDataset(FolderTiles(tiles), 10.0, grid=spec)
    assert len(ds.tile_source.tiles()) == 4 == ds.n_tiles and len(ds.tile_ids()) == 3
    assert "r000_c001" not in ds.tile_ids() and not ds.valid_at([int(ds.side) ** 2 - 1]).any()
    assert ds.tile_of([int(ds.side) ** 2 - 1]).tolist() == [None]
    assert sorted(ds.random_tiles(50, np.random.default_rng(0))) == sorted(ds.tile_ids())
    shutil.move(held, tiles.replace("{id}", "r000_c001"))
    ds.refresh(force=True)
    assert "r000_c001" in ds.random_tiles(50, np.random.default_rng(0))


def test_unit_lookups_and_despeckle_over_patches():
    m = domain.UnitMap(np.array([3, 7, 9]), np.array([1, 2, 0]), -1)
    assert m[7] == 2 and m[4] == -1
    np.testing.assert_array_equal(m[np.array([[9, 3], [5, 7]])], [[0, 1], [-1, 2]])
    assert domain.ByUnit(lambda u: u * 2)[np.array([1, 2])].tolist() == [2, 4]
    rng = np.random.default_rng(0)
    side = 32
    full = rng.integers(0, 3, side * side).astype(np.int16)
    full[rng.random(side * side) < 0.1] = -1
    units = np.flatnonzero(full >= 0)
    np.testing.assert_array_equal(
        despeckle_sparse(units, full[units], side, patch=8), despeckle_3x3(full, side)[units]
    )


def tiled_project(tmp_path, image, **keys) -> Project:
    cfg = write_project(tmp_path / "dira", image, labelers=8, max_iters=2, test=True)
    config.save(cfg.project_dir, project=keys)
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    return Project(cfg.run_root)


def fabricate_labels(p: Project, truth: np.ndarray, n: int = 60) -> None:
    rng = np.random.default_rng(1)
    units = rng.choice(np.flatnonzero(truth >= 0), n, replace=False)
    df = pd.DataFrame(
        {
            "unit": units,
            "label": truth[units],
            "confidence": "high",
            "reason": "",
            "iteration": 0,
            "dropped": False,
            "job": [f"j{i}" for i in range(n)],
        }
    )
    p.write_labels(df)


def test_tiled_all_matches_dense_map_and_predict_tiles(world, tiles, tmp_path):
    truth = np.load(world.with_name("truth.npy")).reshape(-1).astype(int)
    dense = tiled_project(tmp_path / "d", world)
    tiled = tiled_project(tmp_path / "t", tiles)
    for p in (dense, tiled):
        fabricate_labels(p, truth)
        train.train(p)
    mc_dense = np.load(dense.it_dir(0) / "map_class.npy")
    mc, _ = domain.load(tiled.it_dir(0))
    units = mc.units
    assert len(units) == int((mc_dense >= 0).sum())
    assert (np.asarray(mc[units]) == mc_dense[units]).mean() > 0.999
    assert (tiled.it_dir(0) / "model.pkl").exists()

    bundle = save_bundle(tiled)
    b = load_bundle(bundle, {"image": FolderTiles(tiles)})
    out = predict_tiles(b, ["r000_c000", "r001_c001"], tmp_path / "pred")
    side = int(tiled.pipeline.dataset.side)
    for path in out:
        with rasterio.open(path) as src:
            code = src.read(1)
            c0, r0 = ~tiled.pipeline.dataset.unit_transform * (src.transform.c, src.transform.f)
            rows = np.arange(round(r0), round(r0) + src.height)
            cols = np.arange(round(c0), round(c0) + src.width)
            ids = rows[:, None] * side + cols[None, :]
            mapped = code != 255
            assert mapped.mean() > 0.9
            assert (code[mapped] == np.asarray(mc[ids])[mapped]).mean() > 0.99


def test_tiles_cover_every_unit_and_a_tile_maps_its_edges(world, tmp_path):
    dense = RasterDataset(world, 10.0)
    ds = TiledDataset(FolderTiles(cut_world(world, tmp_path / "tiles", n=3)), 10.0)
    every = dense.valid_units
    np.testing.assert_array_equal(ds.units_of_tiles(ds.tile_ids()), every)
    assert None not in set(ds.tile_of(every))
    tid = "r001_c001"  # the middle third of the world, cut through units on its edges
    bounds = next(t.bounds for t in ds.tile_source.tiles() if t.id == tid)
    r0, c0, r1, c1 = unit_boxes(np.array([bounds]), ds.grid_spec())[0]
    side = int(ds.side)
    box = (np.arange(r0, r1)[:, None] * side + np.arange(c0, c1)[None, :]).ravel()
    np.testing.assert_array_equal(ds.units_of_tiles([tid]), np.intersect1d(box, every))
    first = ds.tile_of(ds.units_of_tiles([tid]))
    assert tid in set(first) and len(set(first)) > 1  # an edge unit reads from its first tile
    two = ds.random_tiles(3, np.random.default_rng(0), tiles=ds.tile_ids()[:2])
    assert sorted(two) == ds.tile_ids()[:2]


def test_tiles_around_a_missing_one_map_now_and_encode_again_when_it_lands(world, tmp_path):
    tiles = cut_world(world, tmp_path / "tiles", n=3)
    full = TiledDataset(FolderTiles(tiles), 10.0)
    near = ["r001_c000", "r001_c002", "r000_c001", "r002_c001"]
    whole = {t: full.tile_valid(t) for t in near}
    late = tiles.replace("{id}", "r001_c001")  # the middle tile
    shutil.move(late, tmp_path / "held.tif")
    ds = TiledDataset(FolderTiles(tiles), 10.0, grid=full.grid_spec())
    assert not len(ds.units_of_tiles(["r001_c001"]))
    store = FeatureStore(ds, PixelStatsEncoder(ds), tmp_path / "cache")
    names = {t: store.path(t).name for t in near}
    for t in near:  # a neighbour's own pixels map before the middle lands
        np.testing.assert_array_equal(ds.tile_valid(t), whole[t])
    shutil.move(tmp_path / "held.tif", late)
    ds.refresh(force=True)
    for t in near:  # its features read a unit of margin into the middle: encoded again
        assert store.path(t).name != names[t]


def mapped(it: Path) -> list[str]:
    return json.loads((it / domain.TILES).read_text())


def write_labels(p: Project, units, truth: np.ndarray) -> None:
    units = np.asarray(units, dtype=np.int64)
    df = pd.DataFrame(
        {
            "unit": units,
            "label": truth[units],
            "confidence": "high",
            "reason": "",
            "iteration": 0,
            "dropped": False,
            "job": "j",
        }
    )
    p.write_labels(df)


def test_max_tiles_domain_fills_the_cap_and_counts_classes_per_tile(world, tiles, tmp_path):
    truth = np.load(world.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, tiles, max_tiles=2)
    ds = as_tiled(p.pipeline.dataset)
    write_labels(p, ds.units_of_tiles(["r000_c001"])[::20], truth)
    summary = train.train(p)
    got = mapped(p.it_dir(0))
    assert summary["domain_tiles"] == 2
    units = np.load(p.it_dir(0) / domain.DOMAIN)
    np.testing.assert_array_equal(units, ds.units_of_tiles(got))
    assert set(p.candidates().tolist()) == set(units.tolist())
    counts, k = domain.tile_classes(p.it_dir(0)), len(p.pipeline.classes)
    assert set(counts) == set(got)
    for t in got:  # every class, absent ones too, over the tile's own units
        c = domain.load_map(p.it_dir(0))[ds.units_of_tiles([t])]
        assert counts[t] == np.bincount(c[c >= 0], minlength=k).tolist()
    from dira import export

    res = export.export(p, 0)
    index = json.loads((Path(res["out_dir"]) / "tiles.json").read_text())
    assert index["domain_units"] == len(units) and set(index["tiles"]) >= set(got)


def test_at_the_cap_the_least_diverse_tile_leaves_for_good(world, tiles, tmp_path):
    truth = np.load(world.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, tiles, max_tiles=2)
    ds = as_tiled(p.pipeline.dataset)
    first = p.domain_tiles()
    a, b, c, d = order = first + [t for t in ds.arrived_tiles() if t not in first]
    assert len(set(order)) == 4
    write_labels(p, ds.units_of_tiles([a])[::50], truth)
    k = len(p.pipeline.classes)
    one, mixed = [9] + [0] * (k - 1), [3] * k
    domain.save(p.it_dir(0), None, np.zeros(1), np.zeros(1), [a, b], None, {a: one, b: mixed})
    p.meta["iteration"] = 1
    assert set(p.domain_tiles()) == {b, c}  # a holds labels, and still leaves
    domain.save(p.it_dir(1), None, np.zeros(1), np.zeros(1), [b, c], None, {b: one, c: mixed})
    p.meta["iteration"] = 2
    assert set(p.domain_tiles()) == {c, d}
    domain.save(p.it_dir(2), None, np.zeros(1), np.zeros(1), [c, d], None, {c: one, d: mixed})
    p.meta["iteration"] = 3
    assert set(p.domain_tiles()) == {c, d}  # no new tile: a and b never come back
    domain.save(p.it_dir(3), None, np.zeros(1), np.zeros(1), [c, d])  # an empty map
    assert domain.tile_classes(p.it_dir(3)) == {}


def test_the_seed_maps_whole_tiles_then_every_arrived_tile(tiles, tmp_path):
    grid = Path(tiles.split("{id}")[0]).parent / "grid.geojson"
    g = json.loads(grid.read_text())
    ring = g["features"][0]["geometry"]["coordinates"][0]
    mid = (ring[0][0] + ring[1][0]) / 2
    for pt in ring:  # the area clips the first tile to its west half
        pt[0] = min(pt[0], mid)
    grid.write_text(json.dumps(g))
    clipped = g["features"][0]["properties"]["id"]
    p = tiled_project(tmp_path, tiles)
    ds = as_tiled(p.pipeline.dataset)
    assert clipped in ds.arrived_tiles() and clipped not in ds.arrived_tiles(full=True)
    assert p.domain_tiles() == ds.arrived_tiles(full=True)  # the seed's labelers
    p.meta["iteration"] = 1
    assert p.domain_tiles() == ds.arrived_tiles()


def test_tile_landing_mid_run_joins_the_next_map(world, tiles, tmp_path):
    truth = np.load(world.with_name("truth.npy")).reshape(-1).astype(int)
    late = tiles.replace("{id}", "r000_c001")
    shutil.move(late, tmp_path / "held.tif")
    p = tiled_project(tmp_path, tiles)
    ds = as_tiled(p.pipeline.dataset)
    write_labels(p, ds.units_of_tiles(["r001_c000"])[::10], truth)
    train.train(p)
    assert "r000_c001" not in mapped(p.it_dir(0))
    n = len(np.load(p.it_dir(0) / domain.DOMAIN))
    assert p.read_progress()["mapped"] == [n, n]  # how far the map got, for the page
    shutil.move(tmp_path / "held.tif", late)
    ds.refresh(force=True)
    p.meta["iteration"] = 1
    p.save()
    train.train(p)
    assert "r000_c001" in mapped(p.it_dir(1))
    units = ds.units_of_tiles(["r000_c001"])
    assert len(units) and np.isin(units, p.candidates()).all()
    assert np.isin(units, np.load(p.it_dir(0) / domain.DOMAIN)).mean() < 0.2  # its edges only


def test_check_on_tiles_encodes_one_small_box(tiles, tmp_path):
    cfg = write_project(tmp_path / "dira", tiles, test=True)
    out = check.check(cfg)
    assert out["ok"], out["errors"]
    assert out["dataset"]["tiled"] and 0 < out["dataset"]["checked_units"] <= check.CHECK_UNITS**2
    assert not list(cfg.cache_dir.glob("tiles/*.npy"))


def test_tiled_loop_iteration_with_fake_agents(world, tiles, tmp_path, monkeypatch):
    from dira.memory import Memory
    from dira.spatial import Explorer
    from tests.conftest import ADVANCED
    from tests.fixtures.fake_cli import install

    install(tmp_path, monkeypatch.setenv, FAKE_ERROR="0.1")
    cfg = write_project(tmp_path / "dira", tiles, labelers=8, max_iters=2, test=True)
    config.save(cfg.project_dir, project={"budget_usd": 5.0}, advanced=ADVANCED)
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    log = loop.run(p, 2)
    assert [r["iteration"] for r in log] == [0, 1]
    for t in (0, 1):
        d = p.it_dir(t)
        units = np.load(d / domain.DOMAIN)
        cv = json.loads((d / "cv.json").read_text())
        assert cv["domain_units"] == len(units) > 0
        assert len(list((d / "panels").glob("panel_*.png"))) == 4
        nxt = json.loads((d / "next.json").read_text())
        ds = as_tiled(p.pipeline.dataset)
        fresh = np.array(nxt.get("uncertain", []), dtype=np.int64)  # the last one stops
        assert np.isin(fresh, units).all()
        assert sorted(mapped(d)) == sorted(ds.arrived_tiles())  # max_tiles 0: all
        assert len(units) == len(ds.units_of_tiles(ds.tile_ids()))
        judge = json.loads((d / "judge.json").read_text())
        for m in judge["panels_meta"]:  # every view the judge saw is on the map
            assert np.isin(quadtree.unit_grid(ds, m["path"]), units).any()
    out = Path(p.meta["out_dir"])
    assert (out / "tiles.json").exists() and (out / "labels.geojson").exists()
    mem = Memory(p.root)
    ex = Explorer(p, p.pipeline, mem, "nobody")
    assert "views start" not in ex.doc()  # the demo grid is small enough to view whole


def test_the_box_index_finds_exactly_the_overlapping_boxes():
    from dira.tiles import BoxIndex

    rng = np.random.default_rng(0)
    corner = rng.integers(0, 1000, (500, 2))
    boxes = np.hstack([corner, corner + rng.integers(0, 60, (500, 2))])  # some empty
    q0 = rng.integers(-20, 1020, (300, 2))
    query = np.hstack([q0, q0 + rng.integers(1, 120, (300, 2))])
    qi, bi = BoxIndex(boxes).pairs(query)
    b, q = boxes[None], query[:, None]
    meet = (
        (q[..., 0] < b[..., 2])
        & (q[..., 2] > b[..., 0])
        & (q[..., 1] < b[..., 3])
        & (q[..., 3] > b[..., 1])
    )
    want = np.argwhere(meet)
    assert np.array_equal(np.stack([qi, bi], axis=1), want)
