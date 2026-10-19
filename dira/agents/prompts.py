# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Prompts and response schemas for the two sub-agent roles. Each stays under 400 words."""

from __future__ import annotations

from typing import Any

from dira import quadtree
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
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 10},
        "improve": {"type": "string"},
        "views": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["path", "note"],
                "additionalProperties": False,
            },
        },
        "tasks": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["task", "path"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["score", "improve", "views", "tasks"],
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
REOPEN_RULE = (
    "A reopened task is a location that came back because it is hard: read its earlier label "
    "and reasons.\n"
)
MISTAKE_RULE = (
    "A `review` task is a labeled location the model disputes; its line shows the label, the "
    "model's class and confidence, and the earlier reason.\n"
    "`read` it, then `review_mistake`: correct when the label is wrong and you can name the "
    "right class, defend when it is right or you cannot tell.\n"
    "After correct, answer with the right class for the location; it replaces the label. "
    "After defend, the label stays and the reply gives a new unlabeled location: `read` and "
    "label that one from the imagery.\n"
)
EXPLORE_RULE = (
    "An `explore` task names an area, not a site: if you claim it, its view is the judge's. Move "
    "through views to find a place that fits the task, then pin your site with `claim_task` "
    "again, giving `x` and `y` as percent from the left and top of the latest view; label the "
    "site at the lon and lat of the reply.\n"
)
LABEL_RULE = (
    "Label the square outlined in red at the center only, not its surroundings.\n"
    "{pick}\n"
    "Give a reason naming what you saw.\n"
)
PICK = {
    True: "Pick the best class. Answer unknown when the imagery does not let you decide.",
    False: "Pick the best class; every site takes one class, so commit to the likeliest.",
}
WEB_RULE = (
    "You may search and fetch the web for context: the region, the season, crop calendars, and "
    "how each class looks here. The imagery decides the label; never label from the web alone.\n"
)
MEMORY_RULE = (
    "Whenever you need more context, `read_memory` with a `path` shows every note, judge "
    "finding and task at that view, above it and inside it; plain, it refreshes the brief, "
    "findings and open tasks above and adds the labels each view holds and the newest notes.\n"
)
MEMORY_RULE_NO_NOTES = (
    "Whenever you need more context, `read_memory` with a `path` shows every judge finding "
    "and task at that view, above it and inside it; plain, it refreshes the brief, findings "
    "and open tasks above and adds the labels each view holds.\n"
)
NOTE_RULE = (
    "At the end, if you learned a rule, test or view that helps agents labeling other "
    'locations, `write_memory` it with the `path` it applies to ("" for the whole region). '
    "A description of your own location is not one: its values and decision belong in your "
    "answer."
)


def label_rule(abstain: bool) -> str:
    return LABEL_RULE.format(pick=PICK[abstain])


def split_answers(pipeline: Pipeline) -> tuple[list[str], list[str]]:
    """The classes without subclasses, and the subclasses that stand in for the rest."""
    main = [c for c in pipeline.classes if c not in pipeline.subclasses]
    return main, [s for c in pipeline.classes for s in pipeline.subclasses.get(c, [])]


def answers(pipeline: Pipeline) -> list[str]:
    """The class names a labeler may answer: the classes, with any class that has subclasses
    replaced by them (a subclass is stored as its class)."""
    main, subs = split_answers(pipeline)
    return main + subs


def class_line(pipeline: Pipeline, abstain: bool = True) -> str:
    """The answers a labeler may give, as the prompt states them; with `abstain`, also unknown."""
    tail = ", or unknown." if abstain else "."
    main, subs = split_answers(pipeline)
    if not subs:
        return f"Classes: {', '.join(pipeline.classes)}{tail}"
    return f"Classes: {', '.join(main)}; for anything else answer one of: {', '.join(subs)}{tail}"


def label_schema(pipeline: Pipeline, abstain: bool = True) -> dict:
    """The labeler's answer schema: any label string with `abstain` (an answer that names no
    class is stored as an abstention), else one of `answers` and nothing else."""
    if abstain:
        return LABEL_SCHEMA
    label = {"type": "string", "enum": answers(pipeline)}
    return LABEL_SCHEMA | {"properties": LABEL_SCHEMA["properties"] | {"label": label}}


def labeler(
    pipeline: Pipeline,
    briefing: str,
    *,
    mistakes: bool = True,
    judge: bool = True,
    notes: bool = True,
    history: bool = True,
    web: bool = False,
    abstain: bool = True,
) -> str:
    """The labeler prompt; the flags drop the rules for mechanisms the run's `[ablation]`
    turned off (mistake reviews, judge explore tasks, notes, task history, the web, unknown)."""
    target = " (a judge score of 10 out of 10)" if judge else ""
    rules = CLAIM_RULE
    if history:
        rules += REOPEN_RULE
    if mistakes:
        rules += MISTAKE_RULE
    if judge:
        rules += EXPLORE_RULE
    rules += label_rule(abstain)
    if web:
        rules += WEB_RULE
    rules += MEMORY_RULE if notes else MEMORY_RULE_NO_NOTES
    if notes:
        rules += NOTE_RULE
    return (
        f"Correctly label one location so that we build an excellent map of "
        f"{pipeline.name}{target}.\n\n"
        f"{class_line(pipeline, abstain)}\n\n"
        f"{briefing}\n\n"
        "# Task\n" + rules
    )


def labeler_patch(
    pipeline: Pipeline,
    brief: str,
    caption: str,
    site: dict,
    web: bool = False,
    abstain: bool = True,
) -> str:
    """The prompt of a labeler without tools: the brief, the site and its one attached image."""
    where = f"unit {site.get('unit')}"
    if site.get("lat") is not None and site.get("lon") is not None:
        where += f" at lon {site['lon']:.5f}, lat {site['lat']:.5f}"
    return (
        f"Correctly label one location so that we build an excellent map of "
        f"{pipeline.name}.\n\n"
        f"{class_line(pipeline, abstain)}\n\n"
        f"# Brief\n{brief.strip()}\n\n"
        f"# Location\n{where}.\n"
        f"Attached is one image: {caption}\n\n"
        "# Task\n" + label_rule(abstain) + (WEB_RULE if web else "")
    )


def judge(
    pipeline: Pipeline,
    paths: list[str],
    units: list[int],
    instructions: str = "",
    web: bool = False,
) -> str:
    legend = "; ".join(f"{c}" for c in pipeline.classes)
    owner = instructions.strip()
    owner = f"\n\n# The map owner's instructions\n{owner}" if owner else ""
    unit_m = pipeline.dataset.unit_m
    quoted = ", ".join(f'"{p}" ({n} x {n} units)' for p, n in zip(paths, units))
    where = (
        f"{len(paths)} titled views of the region's quadtree, each named by its path (quadrant "
        "digits from the whole region: 1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right, "
        f'so "2/4" is the bottom-right quarter of the top-right quarter). The views: {quoted}. '
        "Every view shows the imagery on the left and the produced map on the right, the "
        "quadrant grid drawn on both, with the legend below. "
        f"The map's grain is one unit of {unit_m:.4g} m: a boundary cannot be sharper than a "
        "unit, and a feature narrower than one shows as whole units or not at all. "
    )
    if pipeline.dataset.tiled:
        where += (
            "The map covers only some tiles of the region, not all of it: black on the "
            "map side is ground not mapped yet (or without imagery); do not score it. "
        )
    elif pipeline.dataset.valid is not None:
        where += "Black on both sides is ground without imagery and without map; do not score it. "
    own = "Score what you see on its own; you have no tools and see no earlier verdict. "
    if web:
        c = pipeline.site(quadtree.center_unit(pipeline.dataset, ""))
        at = "" if c["lat"] is None else f" (center lon {c['lon']}, lat {c['lat']})"
        own = (
            "Score what you see on its own; you see no earlier verdict. You may search the web "
            f"for context on the region{at} and season, but score what the image shows. "
        )
    return (
        f"You judge a map of {pipeline.name}.\n\n"
        f"Attached is one image: {where}"
        f"Classes: {legend}.\n\n"
        "# Task\n"
        f"{own}"
        "Rate the map from 1 (unusable) to 10 (indistinguishable from an expert map) on four "
        "criteria weighed together: spatial coherence (do mapped regions follow real boundaries), "
        "noisiness (salt-and-pepper speckle, isolated wrong units), detail (are features at least "
        "a unit wide kept), and visual plausibility (do the classes match what the image shows). "
        "Judge the map only; do not describe the imagery. "
        "Do not fault blockiness or the unit size, and do not ask for anything finer than a unit: "
        "a label sets one unit's class, so faults are units given the wrong class. Name those. "
        "`views`: for every view, its `path` and a `note` on what the map gets wrong there and "
        "what a labeler should look for; labelers working in that view read it. "
        "`improve`: what it would take to reach 10, which classes are confused where, and what "
        "labels would fix it. "
        "`tasks`, up to three: in `task`, what a labeler should go and label to raise the score, "
        "each with the `path` of the view where it lives (a view's path, or a quadrant of it such "
        'as "2/4/3", or "" for anywhere). Name the class and what to look for, not a location. '
        "Explorers claim these tasks and read that view. Every labeler reads this before "
        "choosing a site."
        f"{owner}"
    )
