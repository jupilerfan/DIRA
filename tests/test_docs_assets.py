# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""README media stays animated, self-contained, and within its download budgets."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageColor, ImageSequence
from PIL.GifImagePlugin import GifImageFile
from PIL.WebPImagePlugin import WebPImageFile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"


@pytest.mark.parametrize(
    ("name", "format", "budget", "size", "frames", "duration"),
    [
        ("dira-labeling.gif", "GIF", 1_000_000, (960, 620), 11, 10_600),
        ("dira-judge.webp", "WEBP", 2_000_000, (960, 490), 32, 9_200),
    ],
)
def test_readme_animation(name, format, budget, size, frames, duration):
    path = ASSETS / name
    assert path.stat().st_size <= budget
    with Image.open(path) as image:
        assert isinstance(image, (GifImageFile, WebPImageFile))
        assert image.format == format
        assert image.size == size
        assert image.is_animated and image.n_frames == frames
        assert image.info["loop"] == 0
        elapsed = 0
        first = image.convert("RGB").tobytes()
        for frame in ImageSequence.Iterator(image):
            frame.load()
            elapsed += frame.info["duration"]
        assert elapsed == duration
        assert image.convert("RGB").tobytes() != first


def mp4_boxes(path: Path) -> list[str]:
    """The top-level box types of an MP4 file, in order."""
    boxes, end = [], path.stat().st_size
    with path.open("rb") as fh:
        while fh.tell() + 8 <= end:
            start, head = fh.tell(), fh.read(8)
            size, kind = int.from_bytes(head[:4], "big"), head[4:].decode("latin-1")
            if size == 1:
                size = int.from_bytes(fh.read(8), "big")
            boxes.append(kind)
            if size < 8:
                break
            fh.seek(start + size)
    return boxes


def test_explainer_video_streams_from_the_start_within_budget():
    path = ASSETS / "dira-explainer.mp4"
    assert path.stat().st_size <= 25_000_000
    boxes = mp4_boxes(path)
    assert boxes[0] == "ftyp"
    assert boxes.index("moov") < boxes.index("mdat")  # faststart: plays before it downloads
    assert "docs/assets/dira-explainer.mp4" in (ROOT / "README.md").read_text()


def test_judge_keeps_large_red_tasks_while_all_three_labelers_zoom():
    with Image.open(ASSETS / "dira-judge.webp") as image:
        panels = [(x, 110, x + 294, 404) for x in (20, 333, 646)]
        overview = [image.crop(box).tobytes() for box in panels]
        for index, frame in enumerate(ImageSequence.Iterator(image)):
            for x in (20, 333, 646):
                title = np.asarray(frame.convert("RGB").crop((x, 60, x + 294, 105)), dtype=int)
                r, g, b = title.transpose(2, 0, 1)
                red = (r > 140) & (r > g + 60) & (r > b + 60)
                assert red.sum() > 400
                rows = np.flatnonzero(red.any(axis=1))
                assert rows[-1] - rows[0] + 1 >= 18
            if index == 15:
                assert all(
                    frame.crop(box).tobytes() != first for box, first in zip(panels, overview)
                )


def test_workflow_primitives_and_readme_order():
    source = (ASSETS / "dira-workflow.svg").read_text()
    svg = ET.fromstring(source)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    names = {e.text for e in svg.findall("svg:text[@class='name']", ns)}
    assert names == {
        "Seed",
        "Dataset",
        "Encoder",
        "Tasks",
        "VLM",
        "Trainer",
        "Map",
        "Sampler",
        "Judge",
    }
    assert svg.find("svg:title", ns) is not None
    assert svg.find("svg:desc", ns) is not None
    colors = [ImageColor.getrgb(f"#{c}") for c in re.findall(r"#([0-9a-f]{3,6})\b", source)]
    assert all(color == (37, 99, 235) or len(set(color)) == 1 for color in colors)
    assert len(svg.findall("svg:path[@class='loop']", ns)) == 7
    marker = svg.find("svg:defs/svg:marker[@id='loop-arrow']/svg:path", ns)
    assert marker is not None and marker.attrib["fill"] == "#2563eb"
    readme = (ROOT / "README.md").read_text()
    positions = [
        readme.index(f"docs/assets/{name}")
        for name in ("dira-workflow.svg", "dira-labeling.gif", "dira-judge.webp")
    ]
    assert positions == sorted(positions)
