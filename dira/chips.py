# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""PNG chips for the `read` tool: one stretch decision, resize to a fixed size, red unit outline,
and one sheet per call so a multi-step read reaches the model as a single image."""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

HEADER_PX = 28


def to_uint8(scaled: np.ndarray) -> np.ndarray:
    """(C, H, W) in [0, 1] to uint8 (H, W, C)."""
    return (scaled * 255).astype(np.uint8).transpose(1, 2, 0)


def stretch_fixed(x: np.ndarray, lo, hi) -> np.ndarray:
    """(C, H, W) float with NaN to uint8 by a fixed linear stretch from `lo` to `hi` (scalars or
    one value per plane), so chips compare across sites; NaN renders black."""
    lo = np.asarray(lo, dtype=np.float32).reshape(-1, 1, 1)
    hi = np.asarray(hi, dtype=np.float32).reshape(-1, 1, 1)
    y = np.nan_to_num(np.asarray(x, dtype=np.float32) - lo, nan=0.0) / np.maximum(hi - lo, 1e-6)
    return to_uint8(np.clip(y, 0, 1))


def stretch_percentile(x: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    """(C, H, W) float with NaN to uint8; one percentile stretch shared by all channels so a
    false-color composite keeps its band ratios."""
    ok = np.isfinite(x)
    if not ok.any():
        return to_uint8(np.zeros_like(x))
    a, b = np.percentile(x[ok], [lo, hi])
    b = b if b > a else a + 1e-6
    return to_uint8(np.clip((np.nan_to_num(x, nan=a) - a) / (b - a), 0, 1))


def to_rgb(planes: np.ndarray, stretch: tuple | None = None) -> np.ndarray:
    """One or three (H, W) planes to an (H, W, 3) uint8 image by a fixed `(lo, hi)` stretch, or
    the planes' own 2..98 percentiles without one. Grayscale is replicated."""
    planes = np.asarray(planes, dtype=np.float32)
    px = stretch_percentile(planes) if stretch is None else stretch_fixed(planes, *stretch)
    if px.shape[2] == 1:
        px = np.repeat(px, 3, axis=2)
    return np.ascontiguousarray(px)


def chip(rgb: np.ndarray, out_px: int = 448, box_frac: float | None = None) -> PILImage.Image:
    """An (H, W, 3) image resized to `out_px` square (nearest up, box down) with a 2 px red frame
    around the centered square covering `box_frac` of the width."""
    h, w = rgb.shape[:2]
    img = PILImage.fromarray(np.ascontiguousarray(rgb))
    if (h, w) != (out_px, out_px):
        method = PILImage.Resampling.NEAREST if out_px >= max(h, w) else PILImage.Resampling.BOX
        img = img.resize((out_px, out_px), method)
    if box_frac:
        side = max(int(round(box_frac * out_px)), 1)
        a = (out_px - side) // 2
        box = [a - 2, a - 2, a + side + 1, a + side + 1]
        ImageDraw.Draw(img).rectangle(box, outline=(255, 0, 0), width=2)
    return img


def png(img: PILImage.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def sheet_image(
    tiles: list[tuple[str, np.ndarray]],
    out_px: int = 448,
    box_frac: float | None = None,
    gap: int = 8,
) -> PILImage.Image:
    """Every (label, rgb) tile on a near-square grid (1x1, 2x2, 3x2 for five, 3x3),
    more columns than rows when the count is not a square, each tile a `chip` under a header
    strip with its label. Coding-model CLIs may pass a single image per request, so every step
    of a read travels in this one sheet."""
    n = len(tiles)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    head = HEADER_PX if any(lab for lab, _ in tiles) else 0
    tile_h = out_px + head
    size = (cols * out_px + (cols - 1) * gap, rows * tile_h + (rows - 1) * gap)
    out = PILImage.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=20)
    for i, (lab, rgb) in enumerate(tiles):
        x = (i % cols) * (out_px + gap)
        y = (i // cols) * (tile_h + gap)
        if head:
            draw.text((x + 4, y + 3), lab, fill=(0, 0, 0), font=font)
        out.paste(chip(rgb, out_px, box_frac), (x, y + head))
    return out


def sheet(
    tiles: list[tuple[str, np.ndarray]],
    out_px: int = 448,
    box_frac: float | None = None,
    gap: int = 8,
) -> bytes:
    return png(sheet_image(tiles, out_px, box_frac, gap))
