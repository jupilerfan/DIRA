# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The practice tools: a labeler who cannot decide between classes labels a place of another
period whose class the pipeline's `dira.core.Practice` knows, then sees that class.

`practice` opens one place: it joins the job's `read.Places` allow list (the practice imagery
only) and the reply gives its coordinates. `answer_practice` grades the answer and closes the
place. Each call is one place, with no limit; the site stays readable throughout and the job's
final answer still labels the site. Every draw and answer is appended to `practice.jsonl` in
the job's run directory, when it has one.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from mcp.server.mcpserver.exceptions import ToolError

from dira.core import Pipeline, Practice
from dira.read import Places

TOOLS = ("practice", "answer_practice")
LOG = "practice.jsonl"


def tools(
    coach: Practice,
    pipeline: Pipeline,
    places: Places,
    run_dir: Path | None,
    rng: np.random.Generator,
) -> dict[str, Callable]:
    codes = pipeline.codes()
    truth: list[str] = []  # the open place's class, never shown before the answer

    def append(row: dict) -> None:
        if run_dir is not None:
            with (run_dir / LOG).open("a") as f:
                f.write(json.dumps(row) + "\n")

    def practice(classes: list[str]) -> str:
        """Practice one label on a place of another period whose class is known. Name at least
        two classes you cannot tell apart; read the place at the reply's lon and lat with the
        dataset it names, then give your class with `answer_practice`. Each call is one place;
        practice as often as you need, then label your own location."""
        if places.center is None:
            raise ToolError("claim a task with a location first")
        if places.place is not None:
            raise ToolError("answer the open practice place first, with `answer_practice`")
        asked = sorted({str(c).strip().lower() for c in classes} & set(codes))
        if len(asked) < 2:
            raise ToolError("name at least two classes you cannot tell apart")
        lon, lat, name = coach.find_place(asked, rng, places.center)
        places.place, truth[:] = (float(lon), float(lat)), [name]
        row = {"op": "draw", "unit": places.unit, "classes": asked}
        append(row | {"lon": round(float(lon), 6), "lat": round(float(lat), 6), "truth": name})
        return (
            f"Practice place: lon {lon:.5f}, lat {lat:.5f}, in {coach.period}; its class is one "
            f'of: {", ".join(asked)}. Read it with dataset "{coach.imagery.name}" at that lon '
            "and lat, then answer with `answer_practice`."
        )

    def answer_practice(label: str, reason: str) -> str:
        """Your class for the open practice place, with the `reason`. You see its true class,
        and the practice place closes."""
        if places.place is None:
            raise ToolError("no practice place is open: call `practice` first")
        name = truth.pop()
        ok = codes.get(str(label).strip().lower()) == codes[name]
        append({"op": "answer", "answer": label, "reason": reason, "correct": ok})
        places.place = None
        verdict = "Right" if ok else "Wrong"
        return (
            f"{verdict}: this place was {name} in {coach.period}. Practice again, or label "
            "your location."
        )

    return {"practice": practice, "answer_practice": answer_practice}
