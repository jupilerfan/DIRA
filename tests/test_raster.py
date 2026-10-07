# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""`RasterDataset` turns any GeoTIFF into the square grid the loop expects."""

import numpy as np
import pytest
import rasterio

from dira import raster
from dira.spatial import square_of
from tests.fixtures import rasters


def test_prepare_copies_untiled_input_and_skips_a_ready_one(tmp_path):
    plain = rasters.write(tmp_path / "plain.tif", np.zeros((1, 300, 300), dtype=np.uint8))
    with rasterio.open(plain) as src:
        assert raster.needs_prepare(src)
    out = raster.prepare(plain, tmp_path / "cache")
    assert out.parent == tmp_path / "cache" and out.name.startswith("plain-")
    with rasterio.open(out) as src:
        assert raster.is_tiled(src) and src.overviews(1) and not raster.needs_prepare(src)
    assert raster.prepare(plain, tmp_path / "cache") == out  # cached
    assert raster.prepare(out, tmp_path / "other") == out  # already a COG: read in place


def test_prepared_copies_follow_their_own_source(tmp_path):
    a, b, cache = tmp_path / "a", tmp_path / "b", tmp_path / "cache"
    a.mkdir()
    b.mkdir()
    first = rasters.write(a / "scene.tif", np.full((1, 300, 300), 10, np.uint8))
    second = rasters.write(b / "scene.tif", np.full((1, 300, 300), 90, np.uint8))
    pa, pb = raster.prepare(first, cache), raster.prepare(second, cache)
    assert pa != pb
    with rasterio.open(pb) as src:
        assert src.read(1)[0, 0] == 90
    rasters.write(first, np.full((1, 300, 300), 50, np.uint8))  # a replaced source
    pa2 = raster.prepare(first, cache)
    with rasterio.open(pa2) as src:
        assert pa2 != pa and src.read(1)[0, 0] == 50


def test_geographic_input_is_reprojected_to_utm(tmp_path):
    geo = rasters.geographic(tmp_path / "geo.tif")
    with pytest.warns(UserWarning, match="nodata 0"):
        out = raster.prepare(geo, tmp_path / "cache")
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 32618 and src.nodata == 0 and not src.crs.is_geographic
        assert 2.0 < raster.res_m(src) < 4.0


def test_unit_px_clamps_to_the_lattice_range():
    assert raster.unit_px_for(0.05, 10) == raster.UNIT_PX_MAX
    assert raster.unit_px_for(30.0, 10) == raster.UNIT_PX_MIN
    assert raster.unit_px_for(1.0, 14) == 14
    assert raster.unit_px_for(2.5, 10) == 4
    assert raster.unit_px_for(2.5, None) == 1 and raster.UNIT_PX_MIN == 1


def test_lattice_geometry():
    assert [raster.block_units_for(s) for s in (128, 64, 40, 320)] == [32, 16, 8, 32]
    assert [raster.block_units_for(64, c) for c in (2, 12, 64, 500)] == [8, 12, 64, 64]
    assert raster.block_units_from(None, 2.5) is None and raster.block_units_from(100, 2.5) == 40
    grid = raster.grid_for(256, 256, 1, 40)  # a 100 m block of 2.5 m pixels
    assert (grid.side, grid.blocks_side, grid.block_units, grid.n_blocks) == (280, 7, 40, 49)
    grid = raster.grid_for(4480, 4480, 14)  # a 4480 px NAIP scene in 14 px units
    assert (grid.side, grid.blocks_side, grid.block_units, grid.n_blocks) == (320, 10, 32, 100)
    assert grid.h_units == grid.w_units == 320 and grid.n_units == 102_400
    grid = raster.grid_for(300, 200, 4)
    assert (grid.h_units, grid.w_units, grid.side, grid.blocks_side) == (50, 75, 80, 5)
    with pytest.raises(ValueError, match="lower unit_m"):
        raster.grid_for(40, 40, 4)


def test_non_square_raster_pads_to_a_square_with_invalid_units(tmp_path):
    ds = raster.RasterDataset(rasters.multiband(tmp_path / "mb.tif"), 10.0, cache_dir=tmp_path)
    grid = ds.grid
    assert ds.side == 80 and grid.h_units == 50 and grid.w_units == 75 and ds.n_units == 6400
    assert ds.valid is not None
    valid = ds.valid.reshape(80, 80)
    assert not valid[50:].any() and not valid[:, 75:].any()  # padding
    assert not valid[:5, :5].any() and valid[20:50, 20:75].all()  # the nodata block, the rest
    assert ds.valid[ds.valid_units].all()
    reg = ds.read(*square_of(ds, ""), None, [0], 80)
    assert reg.shape == (1, 4, 80, 80)
    assert np.isnan(reg[0, :, 60:, :]).all() and np.isnan(reg[0, :, :, 76:]).all()
    assert np.isfinite(reg[0, :, 20:50, 20:75]).all()
    u = int(ds.units_in([0])[0])
    win = ds.read(*ds.center(u), 3 * ds.unit_m)
    assert win.shape == (1, 4, 12, 12) and win.dtype == np.float32


def test_a_wide_read_at_px_is_the_block_average(world, tmp_path):
    ds = raster.RasterDataset(world, 10.0, stretch=(0, 255), cache_dir=tmp_path)
    with rasterio.open(world) as src:
        raw = src.read().astype(np.float32)
    px = ds.unit_px
    means = raw.reshape(3, ds.side, px, ds.side, px).mean(axis=(2, 4))
    reg = ds.read(*square_of(ds, ""), None, [0], ds.side)[0]
    assert reg.shape == means.shape and np.abs(reg - means).max() <= 1.0
    quarter = ds.read(*square_of(ds, "1"), None, [0], ds.side // 2)[0]
    assert np.abs(quarter - means[:, : ds.side // 2, : ds.side // 2]).max() <= 1.0


def test_a_read_at_px_scales_planes_like_a_native_read(tmp_path):
    class Scaled(raster.RasterDataset):
        def planes(self, arr):
            return super().planes(arr) * 10

    ds = Scaled(rasters.stack(tmp_path / "st.tif"), cache_dir=tmp_path)
    with rasterio.open(ds.path) as src:
        raw = src.read(ds._indexes(1)).astype(np.float32)
    reg = ds.read(*square_of(ds, ""), None, [1], ds.side)[0]
    assert reg.shape == raw.shape and np.allclose(reg, raw * 10, atol=1e-3)
    mid = ds.side // 2
    win = ds.read(*ds.center(ds.side * mid + mid), ds.unit_m, times=[1])[0]
    assert np.allclose(win, reg[:, mid : mid + 1, mid : mid + 1])


def test_read_at_a_unit_center_is_the_units_pixels(world, tmp_path):
    ds = raster.RasterDataset(world, 10.0, cache_dir=tmp_path)
    with rasterio.open(world) as src:
        raw = src.read().astype(np.float32)
    px = ds.unit_px
    for size in (px, px + 1, 3 * px, 3 * px + 1):
        off = (size - px) // 2
        pad = np.pad(raw, ((0, 0), (size, size), (size, size)), constant_values=np.nan)
        for u in (0, ds.side - 1, ds.side * 31 + 17, ds.n_units - 1):
            row, col = divmod(u, ds.side)
            r0, c0 = row * px - off + size, col * px - off + size
            got = ds.read(*ds.center(u), size * ds.unit_m / px, None)[0]
            np.testing.assert_array_equal(got, pad[:, r0 : r0 + size, c0 : c0 + size])


def test_a_dataset_on_another_grid_reads_the_same_ground(world, tmp_path):
    ds = raster.RasterDataset(world, 10.0, cache_dir=tmp_path)
    with rasterio.open(world) as src:
        raw, t, epsg = src.read(), src.transform, src.crs.to_epsg()
    crop = rasters.write(
        tmp_path / "crop.tif",
        raw[:, 7:200, 5:230].copy(),
        epsg=epsg,
        res=t.a,
        origin=(t.c + 5 * t.a, t.f - 7 * t.a),
    )
    other = raster.RasterDataset(crop, 10.0, cache_dir=tmp_path)
    assert other.unit_transform != ds.unit_transform  # its own grid, shifted by 7 and 5 pixels
    ll = ds.center(ds.side * 20 + 30)
    np.testing.assert_array_equal(
        other.read(*ll, 3 * ds.unit_m, None), ds.read(*ll, 3 * ds.unit_m, None)
    )


def test_lonlat_and_unit_transform(world, tmp_path):
    ds = raster.RasterDataset(world, 10.0, cache_dir=tmp_path)
    info = raster.inspect(world)
    ll = ds.lonlat(0)
    assert ll is not None
    lon, lat = ll
    w, s, e, n = info["bounds_wgs84"]
    assert w <= lon <= e and s <= lat <= n
    t = ds.unit_transform
    assert (t.a, t.e) == (10.0, -10.0) and (t.c, t.f) == (400000.0, 4300000.0)
    units = ds.unit_xy
    assert units is not None
    assert np.allclose(units[0], (400005.0, 4299995.0))
    assert np.allclose(units[1], (400015.0, 4299995.0))


def test_description_bands_and_stretch(world, tmp_path):
    ds = raster.RasterDataset(world, 10.0, description="A test world.", cache_dir=tmp_path)
    assert ds.description.startswith("A test world. 3 bands (r, g, b), 2.5 m pixels")
    assert "10 x 10 m square" in ds.description and ds.true_color == ("r", "g", "b")
    assert isinstance(ds.stretch, tuple)
    lo, hi = (np.asarray(v) for v in ds.stretch)  # auto: percentiles of the true-color planes
    assert lo.shape == (3,) and (hi > lo).all() and hi.max() <= 255
    fixed = raster.RasterDataset(world, 10.0, stretch=(0, 255), cache_dir=tmp_path)
    assert fixed.stretch == (0, 255)
    odd = rasters.write(
        tmp_path / "odd.tif",
        np.zeros((2, 100, 100), dtype=np.uint8),
        descriptions=("Band 1", "1st"),
    )
    with rasterio.open(odd) as src:
        assert raster.band_names(src) == ["band_1", "b2"]
    gray = raster.RasterDataset(odd, 10.0, cache_dir=tmp_path)
    assert gray.true_color is None and "grayscale (band_1)" in gray.description


def test_inspect_reports_facts_and_a_suggestion(world, tmp_path):
    info = raster.inspect(world)
    assert info["exists"] and (info["width"], info["height"], info["count"]) == (256, 256, 3)
    assert info["epsg"] == 32618 and not info["geographic"] and info["res_m"] == 2.5
    assert info["bands"] == ["r", "g", "b"] and info["nodata"] is None
    s = info["suggest"]  # one pixel per unit by default
    assert (s["unit_m"], s["unit_px"], s["side"], s["n_blocks"]) == (2.5, 1, 256, 64)
    assert (s["block_m"], s["block_units"], s["block_source"]) == (80.0, 32, "auto")
    assert s["padded_share"] == 0 and s["labelers"] == 9 and s["max_iters"] == 5
    assert s["unit_source"] == "pixel"
    s = raster.inspect(world, 10.0)["suggest"]
    assert (s["unit_m"], s["unit_px"], s["side"], s["n_blocks"]) == (10.0, 4, 64, 16)
    assert s["unit_source"] == "given"
    s = raster.inspect(world, 10.0, 200.0)["suggest"]
    assert (s["block_m"], s["block_units"], s["n_blocks"]) == (200.0, 20, 16)
    assert s["block_source"] == "given" and s["side"] == 80  # padded to whole blocks
    ds = raster.RasterDataset(world, 10.0, block_m=200.0, cache_dir=tmp_path)
    assert ds.block_units * ds.unit_m == 200.0 and ds.n_blocks == 16 and ds.block_units == 20
    geo = raster.inspect(rasters.geographic(tmp_path / "geo.tif"))
    assert geo["geographic"] and geo["needs_prepare"] and 2.0 < geo["res_m"] < 4.0
    assert raster.inspect(tmp_path / "missing.tif") == {
        "path": str(tmp_path / "missing.tif"),
        "exists": False,
    }


def test_default_unit_is_one_pixel(world, tmp_path, monkeypatch):
    from dira import config

    ds = raster.RasterDataset(world, cache_dir=tmp_path)
    assert (ds.unit_px, ds.unit_m, ds.side, ds.n_units) == (1, 2.5, 256, 65_536)
    assert "(one pixel)" in ds.description and ds.read(
        *ds.center(ds.side + 1), 3 * ds.unit_m, None
    ).shape[-2:] == (3, 3)
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "user.toml")
    home = tmp_path / "dira"
    config.save(
        home, project={"image": str(world), "classes": ["a", "b"], "labelers": 9, "max_iters": 3}
    )
    cfg = config.load(home)
    assert "unit_m" not in cfg.project and config.constants_for(cfg)["min_sep_m"] is None
    assert config.constants_for(cfg, ds.unit_m)["min_sep_m"] == 14 * 2.5
