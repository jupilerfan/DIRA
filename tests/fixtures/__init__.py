# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Shared helpers for tests that decode the `read` tool's chips."""

import io

import numpy as np
from PIL import Image

PNG = b"\x89PNG\r\n\x1a\n"


def png_array(data: bytes) -> np.ndarray:
    """(H, W, 3) uint8 pixels of a PNG."""
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def is_red(arr: np.ndarray) -> np.ndarray:
    """Mask of the pure red the `read` tool frames the unit with."""
    return (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 0)
