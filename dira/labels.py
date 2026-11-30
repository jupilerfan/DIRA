# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from mcp.server.mcpserver.exceptions import ToolError
from shapely.geometry import box as rectangle
from shapely.ops import transform

from dira.core import part_path
from dira.dataset import box_at
from dira.layout import transformer

if TYPE_CHECKING:
    from dira.read import JobView

FILE = "labels.parquet"
COLUMNS = ["id", "geometry", "label", "note", "attributes", "job", "iteration", "made_at"]
KEYS = {"shape", "label", "note", "attributes"}
GEO = {
    "version": "1.1.0",
    "primary_column": "geometry",
    "columns": {"geometry": {"encoding": "WKB", "geometry_types": []}},
}


def empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS}).astype(
        {"iteration": "int64"}
    )


def load(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return empty()
    df = pd.read_parquet(path)
    df["geometry"] = shapely.from_wkb(df["geometry"].to_numpy())
    for c in ("id", "label", "note", "attributes", "job", "made_at"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df


def save(path: Path, df: pd.DataFrame) -> None:
    out = df[COLUMNS].reset_index(drop=True).copy()
    out["geometry"] = shapely.to_wkb(np.asarray(out["geometry"], dtype=object))
    table = pa.Table.from_pandas(out, preserve_index=False)
    meta = dict(table.schema.metadata or {}) | {b"geo": json.dumps(GEO).encode()}
    tmp = part_path(Path(path))
    pq.write_table(table.replace_schema_metadata(meta), tmp)
    os.replace(tmp, path)


def append(path: Path, rows: list[dict] | pd.DataFrame) -> None:
    new = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=COLUMNS)
    old = load(path)
    save(path, pd.concat([old, new], ignore_index=True) if len(old) else new)


def labeled(df: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    out = df[df["label"].notna()].sort_values("iteration", kind="stable").reset_index(drop=True)
    codes = {c.lower(): i for i, c in enumerate(classes)}
    out["code"] = [codes[str(c).lower()] for c in out["label"]]
    return out


def draw_tool(view: JobView, classes: list[str], path: Path, job: str, iteration: int):
    by_name = {c.lower(): c for c in classes}

    def draw(labels: list[dict]) -> str:
        """Save points and polygons you see in your current view, or notes.

        labels: a list of items, each {"shape": ..., "label": ..., "note": ..., "attributes": ...}:
        - shape: [x, y] is a point; [[x, y], ...] is a polygon, corners in order. x and y are
          pixels of your current view, from its top-left corner, as the caption gives them.
          No shape: the box of your view, for a note about what you see there.
        - label: one of the classes. A point labels the square under it; a polygon labels
          everything inside it.
        - note: free text for the agents after you, e.g. a rule you learned here.
        - attributes: a dict of any other values to keep with the shape.
        Give a label, a note or both. If one item is wrong, nothing is saved."""
        if not isinstance(labels, list) or not labels:
            raise ToolError('give at least one item, e.g. labels=[{"shape": [x, y], ...}]')
        rows = []
        old = load(path)
        n = len(old)
        for i, item in enumerate(labels, 1):
            try:
                if not isinstance(item, dict) or set(item) - KEYS:
                    raise ValueError(f"the keys are {', '.join(sorted(KEYS))}")
                label, note = item.get("label"), item.get("note")
                if label is None and not (note or "").strip():
                    raise ValueError("give a label, a note or both")
                if label is not None:
                    if str(label).strip().lower() not in by_name:
                        raise ValueError(
                            f"{label!r} is no class; the classes: {', '.join(classes)}"
                        )
                    label = by_name[str(label).strip().lower()]
                geom = view.shape(item.get("shape"))
            except (ValueError, TypeError) as exc:
                raise ToolError(f"item {i}: {exc}. Nothing was saved.") from None
            rows.append(
                {
                    "id": f"{job}/d{n + i}",
                    "geometry": geom,
                    "label": label,
                    "note": (note or "").strip() or None,
                    "attributes": json.dumps(item.get("attributes") or {}),
                    "job": job,
                    "iteration": int(iteration),
                    "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
        save(path, pd.concat([old, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True))
        return "saved " + ", ".join(str(r["id"]) for r in rows)

    return draw


def covers_pick(geom, pick_box: Any) -> bool:
    if geom.geom_type == "Point":
        return bool(pick_box.covers(geom))
    return bool(geom.covers(pick_box.centroid))


def pick_square(lon: float, lat: float, unit_m: float, crs) -> Any:
    square = rectangle(*box_at(crs, lon, lat, unit_m).bounds)
    return transform(transformer(crs, "EPSG:4326").transform, square)


def committed_jobs(path: Path) -> set[str]:
    return set(load(path)["job"].dropna())
