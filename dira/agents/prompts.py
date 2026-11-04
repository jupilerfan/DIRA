# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The labeler prompt and the schema of its answer. It stays under 400 words."""

from __future__ import annotations

from dataclasses import dataclass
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
READ_RULE = (
    "Your task above gives your view's path and, when it has one, your site's lon and lat.\n"
    "`read` names a place on every call: lon and lat, or a path. A path alone moves you to that "
    "view and shows it (drop digits to zoom out, add one to zoom in); a path with x and y, "
    "percent from the left and top of that view, reads that spot. Any dataset reads either way.\n"
)
TASK_RULE = (
    "Your task may carry a hint from the sampler that posted it: what to look for. A task at a "
    "labeled location lists its earlier labels: decide from the imagery whether they hold, and "
    "answer the class you see.\n"
)
REGION_RULE = (
    "Your task has no site yet: it names a region, its view. Move through views inside it to "
    "find a place that fits the task, then pin your site with `pin`, giving `x` and `y` as "
    "percent from the left and top of the latest view (the pin must fall inside the region); "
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
    "that view, above it and inside it; plain, it refreshes the brief and your task above and "
    "adds the labels each view holds and the newest notes.\n"
)
NOTE_RULE = (
    "At the end, if you learned a rule, test or view that helps agents labeling other "
    'locations, `write_memory` it with the `path` it applies to ("" for the whole region). '
    "A description of your own location is not one: its values and decision belong in your "
    "answer."
)


@dataclass(frozen=True)
class Capability:
    tools: tuple[str, ...]  # added to the run's tool server
    rule: str  # added to the labeler prompt


# what a labeler may do beyond reading and labeling, chosen in [labeler] capabilities;
# "web" adds the CLI's own web tools (`Job.web`)
CAPABILITIES = {
    "web": Capability((), WEB_RULE),
    "memory": Capability(("read_memory",), MEMORY_RULE),
    "notes": Capability(("write_memory",), NOTE_RULE),
}
# the capabilities each agent role can have, all on by default; a sampler's `ask` job has no
# DIRA tools, so only the web
ROLES = {"labeler": tuple(CAPABILITIES), "sampler": ("web",)}


def class_line(pipeline: Pipeline) -> str:
    """The answers a labeler may give: the classes, or unknown."""
    return f"Classes: {', '.join(pipeline.classes)}, or unknown."


def labeler(
    pipeline: Pipeline,
    briefing: str,
    region: bool = False,
    capabilities: tuple[str, ...] = tuple(CAPABILITIES),
) -> str:
    """The prompt of a labeler whose task `briefing` gives; the region rule only for a task
    without a site (`region`), the one job that gets `pin`; a capability's rule only when the
    run has it."""
    rules = READ_RULE + TASK_RULE + (REGION_RULE if region else "") + LABEL_RULE
    rules += "".join(c.rule for name, c in CAPABILITIES.items() if name in capabilities)
    return (
        f"Correctly label one location so that we build an excellent map of {pipeline.name}.\n\n"
        f"{class_line(pipeline)}\n\n"
        f"{briefing}\n\n"
        "# How to work\n" + rules
    )
