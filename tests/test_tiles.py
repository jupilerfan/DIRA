# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Tiled mode through the Dataset contract: features encode and cache tile by tile, a run maps
whole tiles (at most `max_tiles` of them), a tile that arrives mid-run joins the next map, and a
saved bundle maps whole tiles elsewhere. The toy `TiledWorld` is the synthetic world whose tiles
arrive as arrived.json lists them."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dira import check, config, domain, loop, train
from dira.project import Project
from dira.tilestore import FeatureStore
from tests.fixtures.parts import TiledWorld, UnitMeans, World, write_project


@pytest.fixture
def image(tmp_path, world) -> Path:
    """A copy of the world, so arrived.json beside it is this test's own."""
    out = tmp_path / "img" / "world.tif"
    out.parent.mkdir()
    shutil.copy(world, out)
    shutil.copy(world.with_name("truth.npy"), out.with_name("truth.npy"))
    return out


def arrive(image: Path, tiles) -> None:
    image.with_name("arrived.json").write_text(json.dumps(list(tiles)))


class SideBySide(UnitMeans):
    concurrent = True  # the store encodes its tiles on every core


@pytest.mark.parametrize("encoder", [UnitMeans, SideBySide])
def test_tiled_features_match_dense(image, tmp_path, encoder):
    dense, tiled = World(image, 10.0), TiledWorld(image, unit_m=10.0)
    F = UnitMeans(dense).encode_all()
    store = FeatureStore(tiled, encoder(tiled), tmp_path / "tiles")
    units = tiled.units_of_tiles(tiled.tile_ids())
    np.testing.assert_allclose(store[units], F[units], rtol=1e-5, atol=1e-5)
    assert store[int(units[7])].shape == (F.shape[1],)


def test_a_tile_landing_mid_read_shifts_no_features(image, tmp_path, monkeypatch):
    every = World(image, 10.0).tile_ids()
    arrive(image, every[1:])  # r0c0 sorts first: its arrival shifts every position after it
    ds = TiledWorld(image, unit_m=10.0)
    units = ds.units_of_tiles(["r3c3"])
    want = FeatureStore(ds, UnitMeans(ds), tmp_path / "a")[units]
    index = ds.tile_index

    def landing(u):  # the tile lands right after a read takes its positions
        out = index(u)
        if "r0c0" not in ds.arrived:
            arrive(image, every)
            ds.refresh(force=True)
        return out

    monkeypatch.setattr(ds, "tile_index", landing)
    got = FeatureStore(ds, UnitMeans(ds), tmp_path / "b")[units]
    assert "r0c0" in ds.arrived
    np.testing.assert_array_equal(got, want)


def test_concurrent_cold_reads_of_a_tile_encode_it_once(image, tmp_path):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    class Slow(UnitMeans):
        calls = 0

        def encode_box(self, row0, col0, rows, cols):
            Slow.calls += 1
            time.sleep(0.2)  # the other reads arrive while this one encodes
            return super().encode_box(row0, col0, rows, cols)

    tiled = TiledWorld(image, unit_m=10.0)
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


def test_a_capped_feature_cache_drops_the_tiles_read_longest_ago(image, tmp_path):
    import os

    tiled = TiledWorld(image, unit_m=10.0)
    enc = UnitMeans(tiled)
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


def tiled_project(tmp_path, image, **keys) -> Project:
    cfg = write_project(tmp_path / "dira", image, labelers=8, max_iters=2, **{"tiled": True} | keys)
    loop.create(cfg.run_root, cfg)
    return Project(cfg.run_root)


def test_a_run_holds_its_disk_to_its_caps(image, tmp_path):
    p = tiled_project(tmp_path, image, cache_gb=1e-9, keep_maps=2)
    assert (p.k["cache_gb"], p.k["keep_maps"]) == (1e-9, 2)
    ds = p.pipeline.dataset
    units = ds.units_of_tiles(ds.tile_ids())
    p.features()[units]
    assert not list((p.project_dir / "cache" / "tiles").glob("*.npy"))  # 1 byte holds no tile
    for t in range(4):
        domain.save(p.it_dir(t), units, np.zeros(len(units), np.int16), np.zeros(len(units)), [])
    p.tidy()
    assert [t for t, _ in p.mapped()] == [2, 3]
    assert not (p.it_dir(0) / domain.DOMAIN).exists() and domain.tiles(p.it_dir(0)) == []


def test_unit_lookups():
    m = domain.UnitMap(np.array([3, 7, 9]), np.array([1, 2, 0]), -1)
    assert m[7] == 2 and m[4] == -1
    np.testing.assert_array_equal(m[np.array([[9, 3], [5, 7]])], [[0, 1], [-1, 2]])
    assert domain.ByUnit(lambda u: u * 2)[np.array([1, 2])].tolist() == [2, 4]


def labels(p: Project, units, truth: np.ndarray) -> None:
    units = np.asarray(units, dtype=np.int64)
    df = pd.DataFrame(
        {
            "unit": units,
            "label": truth[units],
            "confidence": "high",
            "reason": "",
            "iteration": 0,
            "dropped": False,
            "job": [f"j{i}" for i in range(len(units))],
        }
    )
    p.write_labels(df)


def test_tiled_map_matches_the_dense_map(image, tmp_path):
    truth = np.load(image.with_name("truth.npy")).reshape(-1).astype(int)
    dense = tiled_project(tmp_path / "d", image, tiled=False)
    tiled = tiled_project(tmp_path / "t", image)
    some = np.random.default_rng(1).choice(np.flatnonzero(truth >= 0), 60, replace=False)
    for p in (dense, tiled):
        labels(p, some, truth)
        train.train(p)
    mc_dense = np.load(dense.it_dir(0) / "map_class.npy")
    mc, _ = domain.load(tiled.it_dir(0))
    units = mc.units
    assert len(units) == int((mc_dense >= 0).sum())
    assert (np.asarray(mc[units]) == mc_dense[units]).mean() > 0.999
    assert (np.asarray(mc[units]) == mc_dense[units]).all()  # the same model, unit by unit
    assert (tiled.it_dir(0) / "model.pkl").exists()


def mapped(it: Path) -> list[str]:
    return json.loads((it / domain.TILES).read_text())


def test_max_tiles_domain_fills_the_cap_and_counts_classes_per_tile(image, tmp_path):
    truth = np.load(image.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, image, max_tiles=2)
    ds = p.pipeline.dataset
    labels(p, ds.units_of_tiles(["r1c2"])[::20], truth)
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


def test_the_first_map_takes_whole_tiles_then_every_arrived_tile(image, tmp_path, monkeypatch):
    p = tiled_project(tmp_path, image)
    ds = p.pipeline.dataset
    monkeypatch.setattr(ds, "full_tiles", lambda: ["r0c1", "r1c0"])  # the area clips the rest
    assert p.domain_tiles() == ["r0c1", "r1c0"]
    p.meta["iteration"] = 1
    assert p.domain_tiles() == ds.tile_ids()
    p.meta["iteration"] = 0
    monkeypatch.setattr(ds, "full_tiles", lambda: [])  # no whole tile yet: every arrived one
    assert p.domain_tiles() == ds.tile_ids()


def test_at_the_cap_the_least_diverse_tile_leaves_for_good(image, tmp_path):
    arrive(image, ["r0c0", "r0c1", "r1c0", "r1c1"])
    truth = np.load(image.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, image, max_tiles=2)
    ds = p.pipeline.dataset
    a, b = p.domain_tiles()
    labels(p, ds.units_of_tiles([a])[::50], truth)
    k = len(p.pipeline.classes)
    one, mixed = [9] + [0] * (k - 1), [3] * k
    domain.save(p.it_dir(0), None, np.zeros(1), np.zeros(1), [a, b], None, {a: one, b: mixed})
    p.meta["iteration"] = 1
    (c,) = set(p.domain_tiles()) - {b}  # a holds labels, and still leaves for a new tile
    assert c not in (a, b) and b in p.domain_tiles()
    domain.save(p.it_dir(1), None, np.zeros(1), np.zeros(1), [b, c], None, {b: one, c: mixed})
    p.meta["iteration"] = 2
    (d,) = set(p.domain_tiles()) - {c}
    assert d not in (a, b, c)
    domain.save(p.it_dir(2), None, np.zeros(1), np.zeros(1), [c, d], None, {c: one, d: mixed})
    p.meta["iteration"] = 3
    assert set(p.domain_tiles()) == {c, d}  # no new tile: a and b never come back
    domain.save(p.it_dir(3), None, np.zeros(1), np.zeros(1), [c, d])  # an empty map
    assert domain.tile_classes(p.it_dir(3)) == {}


def test_a_tile_landing_mid_run_joins_the_next_map(image, tmp_path):
    every = World(image, 10.0).tile_ids()
    arrive(image, [t for t in every if t != "r3c3"])
    truth = np.load(image.with_name("truth.npy")).reshape(-1).astype(int)
    p = tiled_project(tmp_path, image)
    ds = p.pipeline.dataset
    labels(p, ds.units_of_tiles(["r0c0"])[::10], truth)
    store = p.features()
    key = store.path("r0c0").name
    train.train(p)
    assert "r3c3" not in mapped(p.it_dir(0))
    n = len(np.load(p.it_dir(0) / domain.DOMAIN))
    assert p.read_progress()["mapped"] == [n, n]  # how far the map got, for the page
    arrive(image, every)
    ds.refresh(force=True)
    assert store.path("r0c0").name != key  # an arrival re-keys the features it may touch
    p.meta["iteration"] = 1
    p.save()
    train.train(p)
    assert "r3c3" in mapped(p.it_dir(1))
    units = ds.units_of_tiles(["r3c3"])
    assert len(units) and np.isin(units, p.candidates()).all()
    assert not np.isin(units, np.load(p.it_dir(0) / domain.DOMAIN)).any()


def test_check_on_tiles_encodes_one_small_box(image, tmp_path):
    cfg = write_project(tmp_path / "dira", image, tiled=True)
    out = check.check(cfg)
    assert out["ok"], out["errors"]
    assert out["dataset"]["tiled"] and 0 < out["dataset"]["checked_units"] <= check.CHECK_UNITS**2
    assert not list(cfg.cache_dir.glob("tiles/*.npy"))


def test_tiled_loop_iteration_with_fake_agents(image, tmp_path, monkeypatch):
    from tests.conftest import ADVANCED
    from tests.fixtures.fake_cli import install

    install(tmp_path, monkeypatch.setenv, FAKE_ERROR="0.1")
    cfg = write_project(tmp_path / "dira", image, labelers=8, max_iters=2, tiled=True)
    config.save(cfg.project_dir, advanced=ADVANCED)
    cfg = config.load(cfg.project_dir)
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)
    log = loop.run(p, 2)
    assert [r["iteration"] for r in log] == [0, 1]
    ds = p.pipeline.dataset
    for t in (0, 1):
        d = p.it_dir(t)
        units = np.load(d / domain.DOMAIN)
        summary = json.loads((d / "train.json").read_text())
        assert summary["domain_units"] == len(units) > 0
        if t == 0:  # the last iteration stops at max_iters and samples nothing
            nxt = json.loads((d / "next.json").read_text())
            assert np.isin(np.array(nxt["new_sites"], dtype=np.int64), units).all()
        else:
            assert json.loads((d / "stop.json").read_text())["stop"]
            assert not (d / "next.json").exists()
        assert sorted(mapped(d)) == sorted(ds.tile_ids())  # max_tiles 0: all
        assert len(units) == len(ds.units_of_tiles(ds.tile_ids()))
    out = Path(p.meta["out_dir"])
    assert (out / "tiles.json").exists() and (out / "labels.geojson").exists()


def test_a_tiled_dataset_never_builds_whole_grid_arrays_and_pins_its_grid(image, tmp_path):
    every = World(image, 10.0).tile_ids()
    arrive(image, every[:-1])
    ds = TiledWorld(image, unit_m=10.0)
    last = int(ds.n_units) - 1  # in the tile that has not arrived
    assert not isinstance(ds.valid, np.ndarray) and not isinstance(ds.unit_xy, np.ndarray)
    assert ds.valid[[0, last]].tolist() == [True, False] and ds.unit_xy[[0]].shape == (1, 2)
    assert ds.tile_of([0, last]).tolist() == [every[0], None]
    assert not len(ds.units_of_tiles([every[-1]]))
    p = tiled_project(tmp_path, image)
    assert (
        config.load(p.project_dir).project["grid"] == ds.grid_spec() == p.snapshot.project["grid"]
    )


def test_a_tiled_dataset_must_say_what_a_box_reads(image, tmp_path):
    from tests.fixtures.parts import PIPELINE

    cfg = write_project(tmp_path / "dira", image, tiled=True)
    cfg.pipeline_path.write_text(
        PIPELINE.replace("from tests.fixtures.parts import build  # noqa: E402,F401\n", "")
        + """
import dira  # noqa: E402
from tests.fixtures.parts import Forest, LeastSure, TiledWorld, UnitMeans  # noqa: E402


class Unversioned(TiledWorld):
    version = dira.Dataset.version


def build(cfg):
    data = Unversioned(cfg.image, unit_m=10.0)
    return dira.Pipeline(
        name=cfg.name, classes=["a", "b"], datasets=[data], encoder=UnitMeans(data),
        trainer=Forest(), samplers=[LeastSure()],
    )
"""
    )
    out = check.check(config.load(cfg.project_dir))
    assert out["failed"] == "encoder" and "implement version" in out["errors"][0]


def test_sites_on_tiles_off_the_cap_or_not_arrived(image, tmp_path, monkeypatch):
    from tests.conftest import ADVANCED
    from tests.fixtures.fake_cli import install

    install(tmp_path, monkeypatch.setenv)
    ds = TiledWorld(image, unit_m=10.0)
    tiles = ds.tile_ids()
    units = [int(ds.units_of_tiles([t])[0]) for t in (*tiles[:3], tiles[-1])]
    arrive(image, tiles[:-1])  # the last site's tile has not arrived
    keys = {"tiled": True, "max_tiles": 1, "sites": [ds.lonlat(u) for u in units]}
    cfg = write_project(tmp_path / "dira", image, labelers=4, max_iters=5, **keys)
    config.save(cfg.project_dir, advanced=ADVANCED)
    cfg = config.load(cfg.project_dir)
    assert not any("tiled run that maps" in w for w in check.check(cfg)["warnings"])
    loop.create(cfg.run_root, cfg)
    p = Project(cfg.run_root)

    def whole_grid(*args, **kwargs):
        raise AssertionError("a labels-only Sites run must not enumerate the grid")

    monkeypatch.setattr(p, "candidates", whole_grid)
    monkeypatch.setattr(p.pipeline.dataset, "units_of_tiles", whole_grid)
    log = loop.run(p, 5)  # no map: max_tiles leaves no site out
    assert log[0]["first"]["sites"] == units[:3] and "returned no pick" in log[-1]["stop"]["reason"]
    arrive(image, tiles)
    p.pipeline.dataset.refresh(force=True)  # the tile arrives; the resumed run labels its site
    log = loop.run(p, 5)
    assert log[0]["sample"]["next_sites"] == units[3:] and log[-1]["stop"]["stop"]
    assert sorted(p.labels()["unit"].astype(int)) == sorted(units)
    config.save(cfg.project_dir, project={"maps": True})
    warnings = check.check(config.load(cfg.project_dir))["warnings"]
    assert any("tiled run that maps" in w and "max_tiles 1" in w for w in warnings)
