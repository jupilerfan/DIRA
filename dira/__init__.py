# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""DIRA: Distributed Imagery Reasoning Agents. Turn satellite imagery into a map from zero labels.

The contracts a `dira/pipeline.py` implements: `Pipeline`, `Dataset`, `Encoder`, `Trainer`,
`Sampler` with `Pick` and `SampleContext`, `Annotator`, and `Layout`, the map's pixels. DIRA
ships no implementation of them except `Classify`, the default annotator; the examples folder of
the repository shows some.
"""

from __future__ import annotations

from dira.annotator import Annotator, Classify
from dira.core import Encoder, Pipeline, Trainer
from dira.dataset import IO_LOCK, Dataset
from dira.layout import Layout
from dira.samplers import Pick, SampleContext, Sampler

__version__ = "0.1.0"
__all__ = [
    "Pipeline",
    "Dataset",
    "Encoder",
    "Layout",
    "IO_LOCK",
    "Trainer",
    "Pick",
    "SampleContext",
    "Sampler",
    "Annotator",
    "Classify",
]
