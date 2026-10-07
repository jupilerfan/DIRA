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
from dira.model import despeckle_3x3, despeckle_blocks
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
    assert (tiled.side, tiled.blocks_side) == (dense.side, dense.blocks_side)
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
    concurrent = True  # the store encodes its blocks on every core


@pytest.mark.parametrize("encoder", [PixelStatsEncoder, SideBySide])
def test_tiled_features_match_dense(world, tiles, tmp_path, encoder):
    dense, tiled = pair(world, tiles)
    F = PixelStatsEncoder(dense).encode_all()
    store = FeatureStore(tiled, encoder(tiled), tmp_path / "blocks")
    units = tiled.units_in(range(tiled.n_blocks))
    np.testing.assert_allclose(store[units], F[units], rtol=1e-5, atol=1e-5)
    assert store[int(units[7])].shape == (F.shape[1],)


def test_feature_cache_follows_tile_versions(world, tiles, tmp_path):
    _, tiled = pair(world, tiles)
    store = FeatureStore(tiled, PixelStatsEncoder(tiled), tmp_path / "blocks")
    before = {c: store.path(c).name for c in range(tiled.n_blocks)}
    store.ensure(range(tiled.n_blocks))
    tile = Path(tiles.replace("{id}", "r001_c000"))  # the top-left tile, rewritten brighter
    with rasterio.open(tile, "r+") as dst:
        dst.write(np.clip(dst.read().astype(int) + 40, 0, 255).astype(np.uint8))
    tiled.refresh(force=True)
    after = {c: store.path(c).name for c in range(tiled.n_blocks)}
    changed = {c for c in before if before[c] != after[c]}
    assert 0 in changed and tiled.n_blocks - 1 not in changed  # its corner block, not the far one
    assert 0 < len(changed) < tiled.n_blocks


def test_a_capped_feature_cache_drops_the_blocks_read_longest_ago(world, tiles, tmp_path):
    import os

    _, tiled = pair(world, tiles)
    enc = PixelStatsEncoder(tiled)
    units = tiled.units_in(range(tiled.n_blocks))
    before = FeatureStore(tiled, enc, tmp_path / "free", cache=0)[units]
    size = next((tmp_path / "free").glob("*.npy")).stat().st_size
    cap = 3 * size
    store = FeatureStore(tiled, enc, tmp_path / "blocks", cache=0, max_bytes=cap)
    np.testing.assert_array_equal(store[units], before)
    files = sorted((tmp_path / "blocks").glob("*.npy"))
    assert 0 < len(files) * size <= cap  # trimmed as it wrote
    for i, f in enumerate(files):  # read in this order, the first longest ago
        os.utime(f, (1000 + i, 1000 + i))
    store.block(int(files[0].name.split("-")[0]))  # read again just now: kept
    assert store.trim(size) == size
    assert [f.name for f in (tmp_path / "blocks").glob("*.npy")] == [files[0].name]
    np.testing.assert_array_equal(store[units], before)  # the rest encode again


def test_a_run_holds_its_disk_to_its_caps(tiles, tmp_path):
    cfg = write_project(tmp_path / "dira", tiles, test=True)
    config.save(cfg.project_dir, project={"cache_gb": 1e-9, "keep_maps": 2})
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    assert (p.k["cache_gb"], p.k["keep_maps"]) == (1e-9, 2)
    ds = as_tiled(p.pipeline.dataset)
    units = ds.units_in(range(ds.n_blocks))
    p.features()[units]
    assert not list((cfg.cache_dir / "blocks").glob("*.npy"))  # 1 byte holds no block
    for t in range(4):
        domain.save(p.it_dir(t), units, np.zeros(len(units), np.int16), np.zeros(len(units)), [])
    p.tidy()
    assert [t for t, _ in p.mapped()] == [2, 3]
    assert not (p.it_dir(0) / domain.DOMAIN).exists() and domain.tiles(p.it_dir(0)) == []


def test_blocks_open_only_on_arrived_tiles(world, tiles, tmp_path):
    _, full = pair(world, tiles)
    spec = full.grid_spec()
    held = tmp_path / "held.tif"
    # the bottom-right tile: planned, not arrived
    shutil.move(tiles.replace("{id}", "r000_c001"), held)
    ds = TiledDataset(FolderTiles(tiles), 10.0, grid=spec)
    assert len(ds.tile_source.tiles()) == 4
    blocks = ds.available_blocks()
    corner = ds.n_blocks - 1
    assert corner not in blocks and 0 in blocks
    assert not ds.valid_at([int(ds.side) ** 2 - 1]).any()
    picked = ds.random_blocks(50, np.random.default_rng(0))
    assert corner not in picked and set(picked) <= set(blocks.tolist())
    shutil.move(held, tiles.replace("{id}", "r000_c001"))
    ds.refresh(force=True)
    assert corner in ds.available_blocks()


def test_unit_lookups_and_despeckle_over_blocks():
    m = domain.UnitMap(np.array([3, 7, 9]), np.array([1, 2, 0]), -1)
    assert m[7] == 2 and m[4] == -1
    np.testing.assert_array_equal(m[np.array([[9, 3], [5, 7]])], [[0, 1], [-1, 2]])
    assert domain.ByUnit(lambda u: u * 2)[np.array([1, 2])].tolist() == [2, 4]
    rng = np.random.default_rng(0)
    side, cu = 32, 8
    full = rng.integers(0, 3, side * side).astype(np.int16)
    full[rng.random(side * side) < 0.1] = -1
    units = np.flatnonzero(full >= 0)
    np.testing.assert_array_equal(
        despeckle_blocks(units, full[units], side, cu), despeckle_3x3(full, side)[units]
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


def test_blocks_straddling_tiles_are_available(world, tmp_path):
    dense = RasterDataset(world, 10.0)
    ds = TiledDataset(FolderTiles(cut_world(world, tmp_path / "tiles", n=3)), 10.0)
    have = [c for c in range(dense.n_blocks) if len(dense.units_in(c))]
    assert ds.available_blocks().tolist() == have  # tile edges cut through blocks here
    tiles = ds.arrived_tiles()
    assert set(ds.tiles_of(have)) == set(tiles)
    picked = ds.random_blocks(3, np.random.default_rng(0), tiles=tiles[:2])
    assert len(set(picked)) == 3 and set(ds.tiles_of(picked)) >= set(tiles[:2])
    assert set(picked) <= set(ds.available_blocks(tiles[:2]).tolist())


def test_a_tile_maps_whole_blocks_on_its_edges_included(world, tmp_path):
    dense = RasterDataset(world, 10.0)
    ds = TiledDataset(FolderTiles(cut_world(world, tmp_path / "tiles", n=3)), 10.0)
    tid = "r000_c000"  # a third of the world across, in a grid of quarters
    bounds = next(t.bounds for t in ds.tile_source.tiles() if t.id == tid)
    r0, c0, r1, c1 = unit_boxes(np.array([bounds]), ds.grid_spec())[0]
    side = int(ds.side)
    box = (np.arange(r0, r1)[:, None] * side + np.arange(c0, c1)[None, :]).ravel()
    have = np.intersect1d(box, dense.units_in(range(dense.n_blocks)))
    np.testing.assert_array_equal(ds.units_of_tiles([tid]), have)
    by_centre = np.isin(have, ds.units_in(ds.available_blocks([tid])))
    assert not by_centre.all()  # blocks by centre miss the strip past the last one it holds
    edge = have[~by_centre]  # a label there: its tile maps it
    assert edge[0] in ds.units_of_tiles(ds.tiles_at(edge[:1]))


def test_blocks_along_a_missing_tile_map_their_arrived_part(world, tmp_path):
    tiles = cut_world(world, tmp_path / "tiles", n=3)
    full = TiledDataset(FolderTiles(tiles), 10.0)
    blocks = np.unique(full.block_of(full.units_of_tiles(["r001_c001"])))
    whole = {int(c): full.block_valid(c) for c in blocks}
    late = tiles.replace("{id}", "r001_c001")
    shutil.move(late, tmp_path / "held.tif")
    ds = TiledDataset(FolderTiles(tiles), 10.0, grid=full.grid_spec())
    store = FeatureStore(ds, PixelStatsEncoder(ds), tmp_path / "blocks")
    part = [c for c in whole if 0 < ds.block_valid(c).sum() < whole[c].sum()]
    assert part  # the arrived part of a straddling block maps before its other tile lands
    names = {c: store.path(c).name for c in part}
    shutil.move(tmp_path / "held.tif", late)
    ds.refresh(force=True)
    for c in part:
        assert store.path(c).name != names[c]  # encoded again once the tile lands
        np.testing.assert_array_equal(ds.block_valid(c), whole[c])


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


def test_max_tiles_domain_keeps_labeled_then_last_tiles(world, tiles, tmp_path):
    truth = np.load(world.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, tiles, max_tiles=2)
    ds = as_tiled(p.pipeline.dataset)
    first, last = ds.n_blocks - 1, 0
    a, b = ds.tiles_of([first]), ds.tiles_of([last])
    write_labels(p, ds.units_in([first])[::20], truth)
    summary = train.train(p)
    got = mapped(p.it_dir(0))
    assert summary["domain_tiles"] == 2 and set(a) <= set(got)
    units = np.load(p.it_dir(0) / domain.DOMAIN)
    np.testing.assert_array_equal(units, ds.units_of_tiles(got))
    assert set(p.candidates().tolist()) == set(units.tolist())
    from dira import export

    res = export.export(p, 0)
    index = json.loads((Path(res["out_dir"]) / "tiles.json").read_text())
    assert index["domain_units"] == len(units) and set(index["tiles"]) >= set(got)

    other = sorted(set(ds.arrived_tiles()) - set(got))[0]
    (p.it_dir(0) / domain.TILES).write_text(json.dumps([*a, other]))
    p.meta["iteration"] = 1
    p.save()
    assert p.domain_tiles() == [*a, other]  # the last iteration's tiles, not the fixed order
    write_labels(p, np.r_[ds.units_in([first])[::20], ds.units_in([last])[::20]], truth)
    assert set(p.domain_tiles()) == set(a) | set(b)  # labeled tiles win the cap
    p.meta["constants"]["max_tiles"] = 1
    assert set(p.domain_tiles()) == set(a) | set(b)  # and pass it


def test_capped_domain_takes_the_least_alike_tile_by_signature(world, tiles, tmp_path, monkeypatch):
    truth = np.load(world.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, tiles, max_tiles=2)
    ds = as_tiled(p.pipeline.dataset)
    units = ds.units_in([ds.n_blocks - 1])[::20]
    write_labels(p, units, truth)
    held = ds.tiles_at(units)  # the labeled tiles, in the domain whatever the cap
    p.meta["constants"]["max_tiles"] = len(held) + 1
    others = sorted(set(ds.arrived_tiles()) - set(held))
    sig = {t: np.zeros(4) for t in held} | {t: np.full(4, 0.1 * i) for i, t in enumerate(others)}
    sig[others[-1]] = np.full(4, 9.0)  # a landscape unlike the labeled ones
    monkeypatch.setattr(TiledDataset, "signatures", lambda self: sig)
    assert p.domain_tiles() == [*held, others[-1]]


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
    write_labels(p, ds.units_in([0])[::10], truth)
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


def test_check_on_tiles_encodes_two_blocks(tiles, tmp_path):
    cfg = write_project(tmp_path / "dira", tiles, test=True)
    out = check.check(cfg)
    assert out["ok"], out["errors"]
    assert out["dataset"]["tiled"] and len(list((cfg.cache_dir / "blocks").glob("*.npy"))) <= 2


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
        assert set(ds.block_of(fresh).tolist()) <= set(ds.block_of(units).tolist())
        assert sorted(mapped(d)) == sorted(ds.arrived_tiles())  # max_tiles 0: all
        assert len(units) == len(ds.units_in(ds.available_blocks()))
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
