# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The labeler prompt and the schema of its answer. It stays under 400 words."""

from __future__ import annotations

from typing import Any

from dira.core import Pipeline

LABEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
    },
    "required": ["label", "confidence", "reason"],
    "additionalProperties": False,
}
CLAIM_RULE = (
    "Claim one task with `claim_task`, listing up to five task ids in order of preference, the "
    "most valuable to the map first. You get the first still open; the reply gives your site's "
    "lon and lat and your view's path.\n"
    "`read` names a place on every call: lon and lat, or a path. A path alone moves you to that "
    "view and shows it (drop digits to zoom out, add one to zoom in); a path with x and y, "
    "percent from the left and top of that view, reads that spot. Any dataset reads either way.\n"
)
TASK_RULE = (
    "A task line may carry a hint from the sampler that posted it: what to look for. A task at "
    "a labeled location shows its earlier labels when you claim it: decide from the imagery "
    "whether they hold, and answer the class you see.\n"
)
REGION_RULE = (
    "A task without a unit names a region, its view: move through views inside it to find a "
    "place that fits the task, then pin your site with `claim_task` again, giving `x` and `y` "
    "as percent from the left and top of the latest view (the pin must fall inside the region); "
    "label the site at the lon and lat of the reply.\n"
)
LABEL_RULE = (
    "Label the square outlined in red at the center only, not its surroundings.\n"
    "Pick the best class. Answer unknown when the imagery does not let you decide.\n"
    "Give a reason naming what you saw.\n"
)
WEB_RULE = (
    "You may search and fetch the web for context: the region, the season, crop calendars, and "
    "how each class looks here. The imagery decides the label; never label from the web alone.\n"
)
MEMORY_RULE = (
    "Whenever you need more context, `read_memory` with a `path` shows every note and task at "
    "that view, above it and inside it; plain, it refreshes the brief and open tasks above and "
    "adds the labels each view holds and the newest notes.\n"
)
NOTE_RULE = (
    "At the end, if you learned a rule, test or view that helps agents labeling other "
    'locations, `write_memory` it with the `path` it applies to ("" for the whole region). '
    "A description of your own location is not one: its values and decision belong in your "
    "answer."
)


def class_line(pipeline: Pipeline) -> str:
    """The answers a labeler may give: the classes, or unknown."""
    return f"Classes: {', '.join(pipeline.classes)}, or unknown."


def labeler(pipeline: Pipeline, briefing: str) -> str:
    rules = CLAIM_RULE + TASK_RULE + REGION_RULE + LABEL_RULE + WEB_RULE + MEMORY_RULE + NOTE_RULE
    return (
        f"Correctly label one location so that we build an excellent map of {pipeline.name}.\n\n"
        f"{class_line(pipeline)}\n\n"
        f"{briefing}\n\n"
        "# Task\n" + rules
    )
