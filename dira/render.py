# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import io
import math
from functools import cache

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

OUT_PX = 448
HEADER_PX = 28
PICK = (255, 0, 0)
NOTE = "#ffd600"


@cache
def font(size: int):
    return ImageFont.load_default(size=size)


def limits(planes: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    ok = np.isfinite(planes)
    if not ok.any():
        return 0.0, 1.0
    a, b = (float(v) for v in np.percentile(planes[ok], [lo, hi]))
    return a, (b if b > a else a + 1e-6)


def to_rgb(planes: np.ndarray, stretch: tuple[float, float] | None = None) -> np.ndarray:
    planes = np.asarray(planes, dtype=np.float32)
    lo, hi = limits(planes) if stretch is None else stretch
    scaled = np.clip(np.nan_to_num(planes - lo, nan=0.0) / max(hi - lo, 1e-6), 0, 1)
    px = (scaled * 255).astype(np.uint8).transpose(1, 2, 0)
    if px.shape[2] == 1:
        px = np.repeat(px, 3, axis=2)
    return np.ascontiguousarray(px)


def size_for(width_m: float, height_m: float, longest: int = OUT_PX) -> tuple[int, int]:
    if width_m >= height_m:
        return longest, max(1, round(longest * height_m / width_m))
    return max(1, round(longest * width_m / height_m)), longest


def paint(img: Image.Image, shapes: list[tuple], pick: list | None) -> None:
    d = ImageDraw.Draw(img)
    font13 = font(13)
    for kind, xy, color, text in shapes:
        rgb = ImageColor.getrgb(color)
        if kind == "point":
            (x, y), r = xy[0], 5
            d.ellipse([x - r, y - r, x + r, y + r], outline=rgb, width=2)
            at = (x + 7, y - 7)
        else:
            d.line([*xy, xy[0]], fill=rgb, width=2)
            at = (min(p[0] for p in xy) + 3, min(p[1] for p in xy) + 2)
        if text:
            d.text(at, text, fill=rgb, font=font13, stroke_width=2, stroke_fill=(0, 0, 0))
    if pick is not None:
        d.line([*pick, pick[0]], fill=PICK, width=2)


def sheet(tiles: list[tuple[str, np.ndarray]], gap: int = 8) -> Image.Image:
    n = len(tiles)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    head = HEADER_PX if any(lab for lab, _ in tiles) else 0
    h, w = tiles[0][1].shape[:2]
    out = Image.new(
        "RGB", (cols * w + (cols - 1) * gap, rows * (h + head) + (rows - 1) * gap), "white"
    )
    d = ImageDraw.Draw(out)
    font20 = font(20)
    for i, (lab, rgb) in enumerate(tiles):
        x, y = (i % cols) * (w + gap), (i // cols) * (h + head + gap)
        if head:
            d.text((x + 4, y + 3), lab, fill=(0, 0, 0), font=font20)
        out.paste(Image.fromarray(rgb), (x, y + head))
    return out


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()
