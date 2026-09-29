# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Frozen DINOv2 ViT-S/14 patch tokens as unit features (the `dira-mcp[dinov2]` extra).

The raster is resampled so one unit is one 14 px patch; a 224 px crop yields a 16 x 16 token
grid. One pass over the first three bands, a second over NIR-R-G when the raster has four or
more, so 384 or 768 dimensions per unit. Runs as its own process (`python -m
dira.encoders.dinov2`): torch never loads in the harness.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from dira.encoders.external import SubprocessEncoder
from dira.raster import Grid, RasterDataset, source_id

PATCH = 14
CROP_TOKENS = 16
CROP_PX = PATCH * CROP_TOKENS
DIM = 384
REPO = "facebookresearch/dinov2"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PASSES = {"rgb": (0, 1, 2), "nir": (3, 0, 1)}  # band indexes into the first four bands
BATCH = {"cuda": 256, "mps": 32, "cpu": 16}
CPU_THREADS = 8


def pick_device() -> str:
    import torch  # ty: ignore[unresolved-import]

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def default_batch(dev: str) -> int:
    return BATCH.get(dev.split(":")[0], 16)


def load_model(dev: str | None = None):
    import torch  # ty: ignore[unresolved-import]

    model = torch.hub.load(REPO, "dinov2_vits14", trust_repo=True, verbose=False)
    return model.eval().to(dev or pick_device())


def tokens(model, crops: np.ndarray, bands: tuple[int, int, int], dev: str) -> np.ndarray:
    """(B, C, 224, 224) uint8 -> (B, 256, 384) float32 patch tokens in row-major order."""
    import torch  # ty: ignore[unresolved-import]

    x = torch.from_numpy(crops[:, list(bands)].astype(np.float32) / 255.0)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    with torch.no_grad():
        out = model.forward_features(((x - mean) / std).to(dev))["x_norm_patchtokens"]
    return out.float().cpu().numpy()


def crop_batch(stack: np.ndarray, origins: list[tuple[int, int]]) -> np.ndarray:
    return np.stack(
        [
            stack[:, r * PATCH : (r + CROP_TOKENS) * PATCH, c * PATCH : (c + CROP_TOKENS) * PATCH]
            for r, c in origins
        ]
    )


def encode_stack(
    stack: np.ndarray,
    model=None,
    dev: str | None = None,
    batch: int | None = None,
    passes: dict[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """(C, H, W) uint8 with H, W multiples of 224 -> (H/14 * W/14, 384 * passes) float32; row i
    is the token at (i // (W/14), i % (W/14))."""
    dev = dev or pick_device()
    batch = batch or default_batch(dev)
    model = model or load_model(dev)
    passes = passes or PASSES
    _, h, w = stack.shape
    if h % CROP_PX or w % CROP_PX:
        raise ValueError(f"stack {h}x{w} is not a multiple of {CROP_PX}")
    side_r, side_c = h // PATCH, w // PATCH
    origins = [(r, c) for r in range(0, side_r, CROP_TOKENS) for c in range(0, side_c, CROP_TOKENS)]
    feats = np.zeros((side_r * side_c, DIM * len(passes)), dtype=np.float32)
    rr, cc = np.meshgrid(np.arange(CROP_TOKENS), np.arange(CROP_TOKENS), indexing="ij")
    for i in range(0, len(origins), batch):
        chunk = origins[i : i + batch]
        crops = crop_batch(stack, chunk)
        for k, bands in enumerate(passes.values()):
            off = k * DIM
            tok = tokens(model, crops, bands, dev)
            for j, (r, c) in enumerate(chunk):
                rows = ((rr + r) * side_c + (cc + c)).ravel()
                feats[rows, off : off + DIM] = tok[j]
    return feats


def read_resampled(
    src, r0: int, n: int, grid: Grid, lo: np.ndarray, hi: np.ndarray, planes: list[int]
) -> np.ndarray:
    """(C, n*14, w_pad*14) uint8: the `planes` over grid rows r0..r0+n resampled so one unit
    is PATCH px, zero beyond the imagery."""
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    px = grid.unit_px
    w_pad = math.ceil(grid.w_units / CROP_TOKENS) * CROP_TOKENS
    out = np.zeros((len(planes), n * PATCH, w_pad * PATCH), dtype=np.uint8)
    row_px = (r0 * px, min((r0 + n) * px, src.height))
    if row_px[1] <= row_px[0]:
        return out
    rows_here = math.ceil((row_px[1] - row_px[0]) / px)
    arr = src.read(
        planes,
        window=Window.from_slices(row_px, (0, src.width)),
        out_shape=(len(planes), rows_here * PATCH, grid.w_units * PATCH),
        resampling=Resampling.average if px > PATCH else Resampling.bilinear,
        masked=True,
    )
    from dira.chips import stretch_fixed
    from dira.raster import _nan_where_masked

    block = stretch_fixed(_nan_where_masked(arr), lo, hi).transpose(2, 0, 1)
    out[:, : block.shape[1], : block.shape[2]] = block
    return out


def encode_raster(
    image: Path,
    grid: Grid,
    dev: str | None = None,
    batch: int | None = None,
    planes: list[int] | None = None,
) -> np.ndarray:
    """(side*side, D) float32 features of every grid unit, NaN where there is no imagery.
    `planes` are the 1-based planes to read, default all: one time step of a stack."""
    import rasterio

    from dira.raster import auto_stretch

    dev = dev or pick_device()
    batch = batch or default_batch(dev)
    model = load_model(dev)
    with rasterio.open(image) as src:
        planes = planes or list(range(1, src.count + 1))
        nb = len(planes)
        passes = {"rgb": PASSES["rgb"]} | ({"nir": PASSES["nir"]} if nb >= 4 else {})
        if src.dtypes[0] == "uint8":
            lo, hi = np.zeros(nb, np.float32), np.full(nb, 255.0, np.float32)
        else:
            lo, hi = auto_stretch(src, planes)
        w_pad = math.ceil(grid.w_units / CROP_TOKENS) * CROP_TOKENS
        feats = np.full((grid.n_units, DIM * len(passes)), np.nan, dtype=np.float32)
        for r0 in range(0, grid.h_units, CROP_TOKENS):
            stack = read_resampled(src, r0, CROP_TOKENS, grid, lo, hi, planes)
            if nb < 3:
                stack = np.repeat(stack[:1], 3, axis=0)
            block = encode_stack(stack, model, dev, batch, passes)
            for r in range(min(CROP_TOKENS, grid.h_units - r0)):
                units = (r0 + r) * grid.side + np.arange(grid.w_units)
                feats[units] = block[r * w_pad : r * w_pad + grid.w_units]
    return feats


def main(argv: list[str] | None = None) -> int:
    import torch  # ty: ignore[unresolved-import]

    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--unit-px", type=int, required=True)
    p.add_argument("--side", type=int, required=True)
    p.add_argument("--cells-side", type=int, required=True)
    p.add_argument("--h-units", type=int, required=True)
    p.add_argument("--w-units", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--planes", default=None, help="comma-separated 1-based planes, default all")
    a = p.parse_args(argv)
    planes = [int(x) for x in a.planes.split(",")] if a.planes else None
    grid = Grid(a.unit_px, a.side, a.cells_side, a.side // a.cells_side, a.h_units, a.w_units)
    dev = a.device or pick_device()
    batch = a.batch or default_batch(dev)
    if dev == "cpu":
        torch.set_num_threads(max(1, min(CPU_THREADS, os.cpu_count() or 1)))
    t0 = time.time()
    feats = encode_raster(a.image, grid, dev, batch, planes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, feats.astype(np.float16))
    info = {
        "device": dev,
        "batch": batch,
        "units": int(feats.shape[0]),
        "dims": int(feats.shape[1]),
        "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
        "model": f"{REPO} dinov2_vits14",
    }
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))
    return 0


class DinoV2Encoder(SubprocessEncoder):
    def __init__(
        self,
        dataset: RasterDataset,
        device: str | None = None,
        batch: int | None = None,
        cache_dir: Path | None = None,
    ):
        grid = dataset.grid
        name = f"dinov2-{dataset.source.stem}-{source_id(dataset.source)}-{grid.unit_px}.npy"
        out = Path(cache_dir or dataset.path.parent) / name
        cmd = [sys.executable, "-P", "-m", "dira.encoders.dinov2", str(dataset.path)]
        cmd += ["--unit-px", str(grid.unit_px), "--side", str(grid.side)]
        cmd += ["--cells-side", str(grid.cells_side)]
        cmd += ["--h-units", str(grid.h_units), "--w-units", str(grid.w_units), "--out", str(out)]
        if device:
            cmd += ["--device", str(device)]
        if batch:
            cmd += ["--batch", str(int(batch))]
        cmd += ["--planes", ",".join(map(str, dataset.view_planes()))]  # true color first
        super().__init__(cmd, out)


if __name__ == "__main__":
    sys.exit(main())
