# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The default encoder's statistics are exact, cached, and NaN off the imagery; heavy encoders
stay in their own process."""

import sys

import numpy as np
import rasterio

from dira import raster
from dira.demo import make_world
from dira.encoders.external import SubprocessEncoder
from dira.encoders.pixels import PixelStatsEncoder
from tests.fixtures import rasters


def test_pixel_stats_match_brute_force(tmp_path):
    world = make_world(tmp_path / "demo.tif", size=128)
    ds = raster.RasterDataset(world, 10.0, stretch=(0, 255), cache_dir=tmp_path)
    F = PixelStatsEncoder(ds, chunk_units=8).encode_all()
    assert F.shape == (ds.n_units, 9) and F.dtype == np.float32 and np.isfinite(F).all()
    with rasterio.open(world) as src:
        raw = src.read().astype(np.float32)
    px, s = ds.unit_px, ds.side
    v = raw.reshape(3, s, px, s, px)
    mean, std = v.mean(axis=(2, 4)), v.std(axis=(2, 4))
    pad = np.pad(mean, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    nbr = np.nanmean([pad[:, i : i + s, j : j + s] for i in range(3) for j in range(3)], axis=0)
    want = np.concatenate([mean, std, nbr]).reshape(9, -1).T
    assert np.allclose(F, want, atol=1e-3)


def test_pixel_stats_are_nan_off_the_imagery_and_cached(tmp_path):
    ds = raster.RasterDataset(rasters.multiband(tmp_path / "mb.tif"), 10.0, cache_dir=tmp_path)
    enc = PixelStatsEncoder(ds, cache_dir=tmp_path / "cache")
    F = enc.encode_all()
    assert F.shape == (6400, 12) and ds.valid is not None and enc.path is not None
    assert np.isnan(F[~ds.valid]).all(axis=1).mean() > 0.9  # padding and the nodata corner
    assert np.isfinite(F[ds.valid][:, :4]).all()  # every valid unit has a mean
    assert enc.path.exists()
    again = PixelStatsEncoder(ds, cache_dir=tmp_path / "cache").encode_all()
    assert isinstance(again, np.memmap) and np.array_equal(np.nan_to_num(again), np.nan_to_num(F))


def test_pixel_stats_memmap_equals_in_memory_and_covers_a_stack(tmp_path):
    ds = raster.RasterDataset(rasters.stack(tmp_path / "st.tif"), cache_dir=tmp_path)
    ram = PixelStatsEncoder(ds, chunk_units=32).encode_all()
    disk = PixelStatsEncoder(ds, chunk_units=32, cache_dir=tmp_path / "cache").encode_all()
    assert isinstance(disk, np.memmap) and not isinstance(ram, np.memmap)
    assert ram.shape == disk.shape == (64 * 64, 3 * 12)  # every plane of the stack
    assert np.array_equal(ram, disk, equal_nan=True)
    assert not list((tmp_path / "cache").glob("*.part.npy"))


def test_subprocess_encoder_runs_once_and_memory_maps(tmp_path):
    out = tmp_path / "feats.npy"
    marker = tmp_path / "ran"
    code = (
        "import numpy, pathlib, sys; pathlib.Path(sys.argv[2]).touch(); "
        "numpy.save(sys.argv[1], numpy.arange(12, dtype='float16').reshape(6, 2))"
    )
    enc = SubprocessEncoder([sys.executable, "-c", code, str(out), str(marker)], out)
    F = enc.encode_all()
    assert isinstance(F, np.memmap) and F.shape == (6, 2) and F.dtype == np.float16
    marker.unlink()
    assert SubprocessEncoder(["false"], out).encode_all().shape == (6, 2) and not marker.exists()
