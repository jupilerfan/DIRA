# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""A synthetic world for the quickstart and the tests: four smooth land-cover regions whose hue
follows the class, written as a small georeferenced GeoTIFF, and a ready dira/ project for it."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dira import config, pipelinefile
from dira.config import Config

CLASSES = ["water", "forest", "field", "built"]
COLORS = ["#1f77b4", "#2ca02c", "#bcbd22", "#7f7f7f"]
HUES = np.array([[40, 90, 200], [40, 160, 60], [200, 190, 80], [150, 150, 150]], dtype=np.float32)
PX = 4  # pixels per truth unit
UNIT_M = 10.0
DESCRIPTION = "Synthetic color image: four smooth land-cover regions whose hue follows the class."


def make_world(
    path: Path,
    size: int = 512,
    seed: int = 0,
    noise: float = 25.0,
    epsg: int = 32618,
    origin: tuple[float, float] = (400000.0, 4300000.0),
    res_m: float = 2.5,
) -> Path:
    import rasterio
    from rasterio.transform import from_origin

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = size // PX
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / n
    fields = [np.sin(2 * np.pi * (a * xx + b * yy) + c) for a, b, c in rng.uniform(-2, 2, (4, 3))]
    truth = np.argmax(np.stack(fields), axis=0).astype(np.int16)
    rgb = np.clip(HUES[truth] + rng.normal(0, noise, truth.shape + (3,)), 0, 255).astype(np.uint8)
    img = np.kron(rgb, np.ones((PX, PX, 1), dtype=np.uint8))
    block = min(256, size)
    profile = dict(
        driver="GTiff",
        width=size,
        height=size,
        count=3,
        dtype="uint8",
        crs=f"EPSG:{epsg}",
        transform=from_origin(origin[0], origin[1], res_m, res_m),
        tiled=True,
        blockxsize=block,
        blockysize=block,
        compress="deflate",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(img.transpose(2, 0, 1))
        for i, d in enumerate(("r", "g", "b")):
            dst.set_band_description(i + 1, d)
    np.save(path.with_name("truth.npy"), truth)
    return path


def write_project(
    project_dir: Path, image: Path, labelers: int = 8, max_iters: int = 3, test: bool = False
) -> Config:
    project_dir = Path(project_dir)
    config.save(
        project_dir,
        project={
            "name": "demo",
            "image": str(Path(image).resolve()),
            "description": DESCRIPTION,
            "classes": CLASSES,
            "colors": COLORS,
            "unit_m": UNIT_M,
            "stretch": [0, 255],
            "labelers": int(labelers),
            "max_iters": int(max_iters),
            "encoder": "pixels",
            "trainer": "rf",
        },
    )
    cfg = config.load(project_dir)
    pipelinefile.write_template(cfg)
    if test:
        text = cfg.pipeline_path.read_text().replace(
            "RandomForestTrainer()", "RandomForestTrainer(n_estimators=50)"
        )
        cfg.pipeline_path.write_text(text)
    return cfg
