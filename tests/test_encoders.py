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
    F = PixelStatsEncoder(ds, block_units=8).encode_all()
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
    assert np.isnan(F[~ds.valid]).all(axis=1).mean() > 0.9  # padding and the nodata block
    assert np.isfinite(F[ds.valid][:, :4]).all()  # every valid unit has a mean
    assert enc.path.exists()
    again = PixelStatsEncoder(ds, cache_dir=tmp_path / "cache").encode_all()
    assert isinstance(again, np.memmap) and np.array_equal(np.nan_to_num(again), np.nan_to_num(F))


def test_pixel_stats_memmap_equals_in_memory_and_covers_a_stack(tmp_path):
    ds = raster.RasterDataset(rasters.stack(tmp_path / "st.tif"), cache_dir=tmp_path)
    ram = PixelStatsEncoder(ds, block_units=32).encode_all()
    disk = PixelStatsEncoder(ds, block_units=32, cache_dir=tmp_path / "cache").encode_all()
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


def test_dinov2_stays_out_of_this_process(tmp_path):
    from dira.encoders import dinov2

    assert "torch" not in sys.modules
    ds = raster.RasterDataset(make_world(tmp_path / "d.tif", size=128), 10.0, cache_dir=tmp_path)
    enc = dinov2.DinoV2Encoder(ds, device="cpu", batch=4, cache_dir=tmp_path / "cache")
    cmd = enc.command
    assert cmd[:4] == [sys.executable, "-P", "-m", "dira.encoders.dinov2"]
    assert cmd[4] == str(ds.path)
    assert cmd[cmd.index("--unit-px") + 1] == "4" and cmd[cmd.index("--side") + 1] == "32"
    assert cmd[cmd.index("--device") + 1] == "cpu" and cmd[cmd.index("--batch") + 1] == "4"
    assert enc.path == tmp_path / "cache" / f"dinov2-d-{raster.source_id(ds.source)}-4.npy"
    assert "torch" not in sys.modules
