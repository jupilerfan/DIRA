# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dira.core import Pipeline
    from dira.samplers import Pick

SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}}
WEB_RULE = (
    "You may search and fetch the web for context: the region, the season, crop calendars, and "
    "how each class looks here. The imagery decides the label; never label from the web alone.\n"
)
ROLES = {"labeler": ("web",), "sampler": ("web",)}


def labeler(
    pipeline: Pipeline,
    pick: Pick,
    brief: str,
    capabilities: tuple[str, ...] = ("web",),
    image_budget: int | None = None,
) -> str:
    purpose = f"to build an excellent map of {pipeline.name}" if pipeline.makes_map else ""
    hint = f"\nThe sampler that picked it says: {pick.hint.strip()}" if pick.hint.strip() else ""
    rules = (
        "Your first view is centered on your pick: read with no arguments shows it. Decide from "
        "it; read more (zoom, other dates or bands) only if it does not settle the class.\n"
        "Label your pick with draw: a point at the pick's x, y from the latest caption, or a "
        "polygon around the patch of one class that holds it. A job that does not label its "
        "pick fails.\n"
        f"Every label is one of the classes: {', '.join(pipeline.classes)}. Choose the class that "
        "fits best; there is no unknown.\n"
        "Then answer. Draw a note (no label) only if you learned a rule that helps label other "
        "places.\n"
    )
    if "web" in capabilities:
        rules += WEB_RULE
    if image_budget is not None:
        rules += (
            f"Image budget for this task: {image_budget} images. This is the most, not a target. "
            "Each image reply from read costs one; tables and draw cost none.\n"
        )
    return (
        f"Label one place{' ' + purpose if purpose else ''}.\n\n"
        f"# Brief\n{brief.strip() or 'No brief: work from the imagery.'}\n\n"
        f"# Your pick\nlon {pick.lon:.6f}, lat {pick.lat:.6f}: the {pipeline.unit_m:g} m square "
        f"outlined in red on every image.{hint}\n\n"
        f"# How to work\n{rules}\n"
        "When you are done, answer with a one-line summary of what you labeled."
    )
