# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

from dataclasses import dataclass

DATA_URL = "https://opendata.aiforgood.ai/dira/examples/v1"


@dataclass(frozen=True)
class Case:
    name: str
    task: str
    metric: str
    paper: float
    sha256: str


CASES = {
    c.name: c
    for c in (
        Case(
            "iowa",
            "map corn and soybean, Iowa",
            "macro_f1",
            0.956,
            "5769bd845e66f589d717e8534ea245bbd2fb57e3c60742dfbefc10c17c740079",
        ),
        Case(
            "kansas",
            "map 4 crops, Kansas",
            "macro_f1",
            0.882,
            "8e8fad2e0ba883923f4473ba2792cfe8b934b9a33bd8c4b491ec4ea3159497c1",
        ),
        Case(
            "california",
            "map 3 crops, California",
            "macro_f1",
            0.885,
            "8a6d2072fbd456a9bb88b9e37828f555ba8c42d847d891d867602256efdb6e3d",
        ),
        Case(
            "flevoland",
            "map 9 crops, Netherlands",
            "macro_f1",
            0.660,
            "e3cf68f758209ad31a453c56994d144481d2a829b8d0393aaf348c65b8e98909",
        ),
        Case(
            "marchfeld",
            "map 7 crops, Austria",
            "macro_f1",
            0.380,
            "0a18f77efd55d372da98638ca162b1dc8f172e4967af243e443d365c73a1a0d1",
        ),
        Case(
            "tagus",
            "map 8 crops, Portugal",
            "macro_f1",
            0.437,
            "d8ca313598762b3ed1d9d339c63bebe8bedf6cbb914417dc4139d187a07dc9e8",
        ),
        Case(
            "lower_hutt",
            "map buildings, New Zealand",
            "building_iou",
            0.519,
            "c7e69e7637cb6cf36eacebf38873cbc27b631a6e426c6fc060eac37303bc0a45",
        ),
        Case(
            "lucas",
            "label crops at survey points, EU",
            "accuracy",
            0.75,
            "c8ca7daeb9f5623659e2ce15e6ed658df6b7aff6d68dbe23369a745546ec7bd4",
        ),
        Case(
            "dynamic_world",
            "label land cover at expert points",
            "accuracy",
            0.87,
            "79a4f71b134d95cc89fff777c9b7aeb060da1d0bacfa7227f204ba5f4e53456c",
        ),
        Case(
            "linz_tiles",
            "outline buildings, New Zealand",
            "f1_iou50",
            0.814,
            "1ec28ac5f4ddb03206905d2a69e3543695e1b51c20fabb7b05f4c217dc5e5974",
        ),
    )
}
