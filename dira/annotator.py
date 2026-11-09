# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""What a labeler is asked to make of its task and how its answer is saved. `Classify`, one
class for the square at the task's site, is every pipeline's default annotator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

if TYPE_CHECKING:
    from dira.agents.runner import AgentJobResult
    from dira.core import Pipeline


class Annotator(ABC):
    """
    One kind of annotation: what a labeler is asked to make of its task and how its answer is
    saved. Pass one as `Pipeline(annotator=...)`; the default is `dira.Classify`, one class for
    the square at the task's site. Declare `schema`, the JSON schema of the job's final answer,
    and implement:

    - `instructions(pipeline) -> str`: the prompt's "What to answer" section, everything the
      labeler needs to know about the answer (the classes, how to decide).
    - `ingest(pipeline, res, lon, lat, iteration, run_dir) -> (rows, note)`: the label rows
    (`dira.run.LABEL_COLUMNS`) that one finished job `res` gives its task at the WGS84 place
    `lon`, `lat`, and the
    note that closes the task in the memory. Return at least one row, also for an answer such as
    "nothing here": a place without a row is picked again. `res.data` is the answer, checked
    against `schema`; a failed job never reaches `ingest`. `run_dir` is the job's directory,
    named by its id.
    """

    schema: ClassVar[dict[str, Any]]

    @abstractmethod
    def instructions(self, pipeline: Pipeline) -> str: ...

    @abstractmethod
    def ingest(
        self,
        pipeline: Pipeline,
        res: AgentJobResult,
        lon: float,
        lat: float,
        iteration: int,
        run_dir: Path,
    ) -> tuple[list[dict], str]: ...


class Classify(Annotator):
    """One class, or unknown, for the square at the center of the labeler's site."""

    schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "reason": {"type": "string"},
        },
        "required": ["label", "confidence", "reason"],
        "additionalProperties": False,
    }

    def instructions(self, pipeline: Pipeline) -> str:
        return (
            f"Classes: {', '.join(pipeline.classes)}, or unknown.\n"
            "Label the square outlined in red at the center only, not its surroundings.\n"
            "If your task lists earlier labels, decide from the imagery whether they hold, and "
            "answer the class you see.\n"
            "Pick the best class. Answer unknown when the imagery does not let you decide.\n"
            "Give a reason naming what you saw.\n"
        )

    def ingest(
        self,
        pipeline: Pipeline,
        res: AgentJobResult,
        lon: float,
        lat: float,
        iteration: int,
        run_dir: Path,
    ) -> tuple[list[dict], str]:
        data = cast(dict, res.data)
        answer = str(data["label"]).strip()
        row = {
            "lon": float(lon),
            "lat": float(lat),
            "label": pipeline.codes().get(answer.lower(), -1),
            "answer": answer,
            "confidence": data["confidence"],
            "reason": data["reason"],
            "iteration": iteration,
            "dropped": False,
            "job": run_dir.name,
        }
        return [row], self.note(row)

    @staticmethod
    def note(row: dict) -> str:
        """The memory note of one label row."""
        return f"label: {row['answer']} ({row['confidence']}). {row['reason']}"
