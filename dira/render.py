# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Class maps to paletted PNGs, and panels of an image next to its map with a legend."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageColor, ImageDraw

DEFAULT_COLORS = [
    "#1f77b4",
    "#2ca02c",
    "#bcbd22",
    "#8c564b",
    "#7f7f7f",
    "#e377c2",
    "#17becf",
    "#ff7f0e",
    "#9467bd",
    "#d62728",
]
MIN_SIDE = 448  # panels smaller than this on their long side are upsampled (coarse-pixel cases)


def colors_for(classes: list[str], colors: list[str] | None) -> list[str]:
    cols = colors if colors and len(colors) >= len(classes) else DEFAULT_COLORS
    return list(cols[: len(classes)])


def palette(classes: list[str], colors: list[str] | None) -> np.ndarray:
    return np.array([ImageColor.getrgb(c) for c in colors_for(classes, colors)], dtype=np.uint8)


def rgba_palette(classes: list[str], colors: list[str] | None) -> np.ndarray:
    """(256, 4) uint8: each class code's opaque color, transparent for every other code."""
    out = np.zeros((256, 4), dtype=np.uint8)
    out[: len(classes), :3] = palette(classes, colors)[: len(classes)]
    out[: len(classes), 3] = 255
    return out


def colorize(class_img: np.ndarray, pal: np.ndarray) -> np.ndarray:
    out = np.zeros(class_img.shape + (3,), dtype=np.uint8)
    valid = class_img >= 0
    out[valid] = pal[class_img[valid]]
    return out


def panel(
    rgb: np.ndarray,
    class_img: np.ndarray,
    classes: list[str],
    pal: np.ndarray,
    title: str = "",
    gap: int = 8,
    legend_h: int = 28,
) -> Image.Image:
    left = Image.fromarray(np.ascontiguousarray(rgb))
    if max(left.size) < MIN_SIDE:
        k = MIN_SIDE / max(left.size)
        size = (round(left.width * k), round(left.height * k))
        left = left.resize(size, Image.Resampling.NEAREST)
    right = Image.fromarray(class_img if class_img.ndim == 3 else colorize(class_img, pal))
    if right.size != left.size:
        right = right.resize(left.size, Image.Resampling.NEAREST)
    w, h = left.size
    out = Image.new("RGB", (2 * w + gap, h + legend_h + (18 if title else 0)), (255, 255, 255))
    y0 = 18 if title else 0
    out.paste(left, (0, y0))
    out.paste(right, (w + gap, y0))
    d = ImageDraw.Draw(out)
    if title:
        d.text((4, 2), title, fill=(0, 0, 0))
    x = 4
    for name, col in zip(classes, pal):
        d.rectangle([x, y0 + h + 8, x + 14, y0 + h + 22], fill=tuple(int(v) for v in col))
        d.text((x + 18, y0 + h + 8), name, fill=(0, 0, 0))
        x += 18 + 7 * len(name) + 14
    return out
