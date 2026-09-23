# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Return a run to the start of an iteration, as if the later ones had never run: their
iteration folders, labels, ledger and timing lines go, the memory log loses every record they
wrote (the tasks they posted, the claims and verdicts of their jobs, their judge reviews and
notes) and keeps the tasks posted for the target iteration, and the cells they opened close
again. For waves an outage failed wholesale, which leave a growing pile of open tasks; a
resumed run then labels the target iteration's batch as it would have."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from dira.core import read_json, write_atomic
from dira.memory import OPS, PATH, TASK_KINDS, upgrade
from dira.project import Project

JOB = re.compile(r"^j(\d+)_")


def origin(rec: dict, claimed_at: dict[str, int]) -> int:
    """The iteration whose stage wrote a memory record: a job's iteration for its claims,
    verdicts, releases and notes; the previous iteration for the tasks its `next` posted (seeds
    are posted by their own iteration); the judge's iteration for its reviews and explore tasks."""
    by = str(rec.get("by") or rec.get("creator") or "")
    m = JOB.match(by.split(":")[-1])
    if m:
        return int(m.group(1))
    op, kind, it = rec.get("op"), rec.get("kind"), int(rec.get("iteration") or 0)
    if op == "release":  # written when its claim's job failed: the same iteration
        return claimed_at.get(str(rec.get("id")), -1)
    if kind == "brief":
        return -1
    if kind in ("judge", "explore"):
        return it if kind == "judge" else it - 1
    if kind in TASK_KINDS:
        return it if kind == "seed" else it - 1
    return it


def rollback(root: Path, to: int) -> dict:
    """Roll `root` back to the start of iteration `to` (1 or more); returns what was removed."""
    root = Path(root)
    p = Project(root)
    if not 1 <= to <= p.iteration:
        raise ValueError(f"cannot roll back to iteration {to}: the run is at {p.iteration}")
    opened: set[int] = set()
    for t, d in p.iterations():
        if t >= to:
            opened |= {int(c) for c in read_json(d / "next.json", {}).get("new_cells", [])}
    keep, dropped, claimed_at = [], [], {}
    for line in (root / PATH).read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("op") not in OPS:
            continue
        rec = upgrade(rec)
        if rec["op"] == "claim":
            m = JOB.match(str(rec.get("by", "")).split(":")[-1])
            claimed_at[str(rec["id"])] = int(m.group(1)) if m else -1
        (dropped if origin(rec, claimed_at) >= to else keep).append((line, rec))
    units: dict[str, int] = {}  # a task's unit, from its add and any later locate
    for _, rec in keep + dropped:
        if rec.get("unit") is not None:
            units[str(rec["id"])] = int(rec["unit"])

    def drops(records) -> set[int]:
        return {
            units[str(r["id"])]
            for _, r in records
            if r["op"] == "review" and r.get("decision") == "drop" and str(r["id"]) in units
        }

    write_atomic(root / PATH, "".join(line + "\n" for line, _ in keep))
    labels = p.labels()
    kept = labels[labels["iteration"] < to].reset_index(drop=True)
    undo = drops(dropped) - drops(keep)  # drops the removed iterations' reviews made
    kept.loc[kept["unit"].isin(undo), "dropped"] = False
    p.write_labels(kept)
    for name in ("ledger.jsonl", "timing.jsonl"):
        path = root / name
        if path.exists():
            rows = [x for x in path.read_text().splitlines() if x.strip()]
            kept = [x for x in rows if int(json.loads(x).get("iteration", -1)) < to]
            write_atomic(path, "".join(x + "\n" for x in kept))
    removed = []
    for t, d in p.iterations():
        if t >= to:
            shutil.rmtree(d)
            removed.append(t)
    p.meta["iteration"] = to
    p.meta["active_cells"] = sorted(set(p.meta["active_cells"]) - opened)
    p.save()
    for name in ("run.pid", "run.lock"):
        (root / name).unlink(missing_ok=True)
    p.progress(finished=False, stopped=True, error=None, stage="rolled back", iteration=to)
    return {
        "iteration": to,
        "iterations_removed": removed,
        "memory_records_removed": len(dropped),
        "labels_removed": int((labels["iteration"] >= to).sum()),
        "cells_closed": sorted(opened),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--to", type=int, required=True, help="the iteration to start again from")
    a = ap.parse_args(argv)
    print(json.dumps(rollback(a.root, a.to), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
