# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""An iteration's outputs under dira/out/<name>/: map.tif (class code with the palette as a
colormap, confidence in percent), labels.geojson (every label as a WGS84 point), report.md and
diagnostics.html (the shared memory on a map, every agent's session, and the latency profile). A
run without a trainer has no map.tif."""

from __future__ import annotations

import json
from pathlib import Path

from dira import diagnostics, domain, predict
from dira.core import read_json
from dira.project import Project
from dira.stop import history
from dira.train import SUMMARY

FILES = {
    "map": "map.tif",
    "labels": "labels.geojson",
    "report": "report.md",
    "html": "diagnostics.html",
}
CHANGE_NOTE = (
    "Changed is the share of the pixels mapped in both iterations whose class changed, "
    "what the stop rule reads; it is not accuracy against ground truth."
)


def write_map(project: Project, t: int, out: Path) -> Path:
    """Iteration `t`'s map in the encoder's layout; the windows it did not map stay empty."""
    pipeline, lay = project.pipeline, project.layout
    m = project.current_map(t)
    tags = {"iteration": t, "dira": project.meta["name"]}
    with predict.map_file(out, lay, pipeline.classes, pipeline.colors, tags) as dst:
        for w, at in predict.by_window(lay, m.pixels).items():
            predict.write_window(dst, lay, w, m.pixels[at], m.map_class[at], m.uncertainty[at])
    return out


def write_labels(project: Project, out: Path) -> Path:
    pipeline = project.pipeline
    feats = []
    for r in project.labels().to_dict("records"):
        code = int(r["label"])
        answer = r.get("answer")
        lon, lat = round(float(r["lon"]), 7), round(float(r["lat"]), 7)
        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "class": pipeline.classes[code] if code >= 0 else "unknown",
                    "code": code,
                    "answer": answer if isinstance(answer, str) else None,
                    "confidence": r.get("confidence"),
                    "reason": r.get("reason"),
                    "iteration": int(r["iteration"]),
                    "job": r.get("job"),
                    "dropped": bool(r["dropped"]),
                },
            }
        )
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return out


def _table(rows: list[dict]) -> str:
    head = "| iteration | labels | jobs | labeled | abstained | relabeled | changed | USD |"
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        changed = "-" if r.get("changed") is None else f"{r['changed']:.1%}"
        usd = "-" if not r.get("usd") else f"{r['usd']:.2f}"
        lines.append(
            f"| {r['iteration']} | {r['n_labels']} | {r.get('n', '-')} | {r.get('labeled', '-')} "
            f"| {r.get('abstained', '-')} | {r.get('relabeled', '-')} | {changed} | {usd} |"
        )
    return "\n".join(lines)


def write_report(project: Project, t: int, out: Path) -> Path:
    pipeline, settings = project.pipeline, project.settings
    rows = []
    for r in history(project):
        d = project.it_dir(r["iteration"])
        s = read_json(d / "label_summary.json", {})
        r |= {x: s.get(x) for x in ("n", "labeled", "abstained", "relabeled", "usd")}
        rows.append(r)
    it = project.it_dir(t)
    summary = read_json(it / SUMMARY, {})
    has_map = (it / domain.MAP).exists()
    spent = project.spent_usd()
    tokens = project.tokens()
    used = f"{tokens['input'] + tokens['cache_read']:,} in, {tokens['output']:,} out"
    lines = [
        f"# {project.meta['name']}",
        "",
        f"- Image: `{project.meta['image']}`",
        f"- Classes: {', '.join(pipeline.classes)}",
        f"- Labeled square: {pipeline.unit_m:g} m"
        + (
            f"; map {project.layout.height} x {project.layout.width} pixels, the last iteration "
            f"mapped {summary.get('pixels', 0):,} in {summary.get('windows', 0)} windows"
            if pipeline.makes_map
            else ""
        ),
        f"- Encoder: {type(pipeline.encoder).__name__}; trainer: {type(pipeline.trainer).__name__}"
        if pipeline.makes_map
        else "- No encoder or trainer: the run only labels, it makes no map",
        f"- Runner: {settings.get('runner')} ({settings.get('model')})",
        f"- Iterations done: {len(rows)}; labels: {int(len(project.active_labels()))}; "
        f"tokens: {used}; cost the CLI reported: {'n/a' if spent == 0 else f'${spent:.2f}'}",
        "",
        "## Iterations",
        "",
        _table(rows),
        "",
    ]
    if has_map:
        lines += [CHANGE_NOTE, ""]
    shares = summary.get("class_shares") or {}
    if shares:
        lines += ["## Map class shares", ""]
        lines += [
            f"- {c}: {v:.1%}" if isinstance(v, float) else f"- {c}: {v}" for c, v in shares.items()
        ]
        lines.append("")
    lines += ["## Outputs", ""]
    if has_map:
        lines.append(
            f"- `{out.parent / 'map.tif'}`: band 1 class code (colormap), band 2 confidence in "
            "percent, nodata 255"
        )
    lines += [
        f"- `{out.parent / 'labels.geojson'}`: every label as a WGS84 point with class, "
        "confidence, reason, iteration, job, dropped",
        f"- `{out.parent / 'diagnostics.html'}`: the agents' shared memory replayed by "
        "iteration on a satellite map, and where the run's wall clock went",
        f"- run state: `{project.root}` (resume with `run`, halt with `stop`)",
        "",
    ]
    out.write_text("\n".join(lines))
    return out


def export(
    project: Project, t: int | None = None, out: Path | None = None, full: bool = False
) -> dict:
    """An iteration's outputs (the newest map by default); `full` maps every window of the
    layout with that iteration's model, not only the windows it mapped."""
    t = project.iteration if t is None else int(t)
    done = project.mapped()
    if done and not (project.it_dir(t) / domain.MAP).exists():  # not made yet: the newest map
        t = done[-1][0]
    has_map = bool(done)
    out = Path(out) if out is not None else Path(project.meta["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    f = {k: out / v for k, v in FILES.items()}
    paths = {}
    if has_map:
        made = predict.full_map(project, t, f["map"]) if full else write_map(project, t, f["map"])
        paths["map"] = str(made)
    paths |= {
        "labels": str(write_labels(project, f["labels"])),
        "report": str(write_report(project, t, f["report"])),
        "html": str(diagnostics.write(project, t, f["html"])),
    }
    return {"iteration": t, "out_dir": str(out)} | paths
