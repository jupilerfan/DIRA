# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Prompts and response schemas for the two sub-agent roles. Each stays under 400 words."""

from __future__ import annotations

from dira.core import Case

LABEL_SCHEMA = {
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
                    "goal": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["goal", "path"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["score", "improve", "views", "tasks"],
    "additionalProperties": False,
}
CLAIM_RULE = (
    "Claim one task with `claim_task`, listing up to five task ids in order of preference, the "
    "most valuable to the map first. You get the first still open; `read` then fetches its "
    "location.\n"
    "A reopened task is a location that came back because it is hard: read its earlier label "
    "and reasons.\n"
)
MISTAKE_RULE = (
    "A `mistake` task is a labeled location the model disputes; its line shows the label, the "
    "model's class and confidence, and the earlier reason.\n"
    "`read` it, then `review_mistake`: drop when the label is wrong or you cannot tell, defend "
    "when it is right.\n"
    "After defend, `read` moves to the most similar unlabeled location the map gives the "
    "model's class: label that one. After drop, label the location yourself.\n"
)
EXPLORE_RULE = (
    "A `goal` task names no location: if you claim it, explore the area and pick one yourself.\n"
    "`read` with a `path` shows a view: imagery beside the current map, cut into quadrants 1 "
    'top-left, 2 top-right, 3 bottom-left, 4 bottom-right; zoom by path ("2", then "2/4"), '
    "starting at the judge's view if any.\n"
    "Pin your location with `claim_task` again, giving `x` and `y` as percent from the left and "
    "top of the latest view.\n"
    "`read` then shows it beside the map.\n"
)
LABEL_RULE = (
    "Label the square outlined in red at the center only, not its surroundings.\n"
    "Pick the best class. Answer unknown when the imagery does not let you decide.\n"
    "Give a reason naming what you saw.\n"
)
MEMORY_RULE = (
    "Whenever you need more context, `read_memory` with a `path` shows every note, judge "
    "finding and task at that view, above it and inside it; plain, it refreshes the brief, "
    "findings and open tasks above and adds the labels each view holds and the newest notes.\n"
)
NOTE_RULE = (
    "At the end, if you learned a rule, test or view that helps agents labeling other "
    'locations, `write_memory` it with the `path` it applies to ("" for the whole region). '
    "A description of your own location is not one: its values and decision belong in your "
    "answer."
)


def labeler(case: Case, briefing: str) -> str:
    classes = ", ".join(case.classes)
    return (
        f"Your goal is to correctly label one location so that we build an excellent map of "
        f"{case.name} (a judge score of 10 out of 10).\n\n"
        f"Classes: {classes}, or unknown.\n\n"
        f"{briefing}\n\n"
        "# Task\n" + CLAIM_RULE + MISTAKE_RULE + EXPLORE_RULE + LABEL_RULE + MEMORY_RULE + NOTE_RULE
    )


def judge(case: Case, paths: list[str], units: list[int]) -> str:
    legend = "; ".join(f"{c}" for c in case.classes)
    unit_m = case.dataset.unit_m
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
    if case.dataset.valid is not None:
        where += "Black on both sides is ground without imagery and without map; do not score it. "
    return (
        f"You judge a map of {case.name}.\n\n"
        f"Attached is one image: {where}"
        f"Classes: {legend}.\n\n"
        "# Task\n"
        "Score what you see on its own; you have no tools and see no earlier verdict. "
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
        "`tasks`, up to three: what a labeler should go and label to raise the score, each with "
        "the `path` of the view where it lives (a view's path, or a quadrant of it such as "
        '"2/4/3", or "" for anywhere). Name the class and what to look for, not a location. '
        "Explorers claim these goals and read that view. Every labeler reads this before "
        "choosing a site."
    )
