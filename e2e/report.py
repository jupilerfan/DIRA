# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The report of one end-to-end run, from the files DIRA writes and the truth the agents never
saw: report/summary.json, summary.md, <case>-map.png and <case>-overlay.png."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.warp import Resampling, reproject
from rasterio.warp import transform as warp_xy
from sklearn.metrics import f1_score

from dira import chips, render
from dira.agents.runner import read_jsonl
from dira.core import read_json
from dira.diagnostics import run_dirs
from dira.project import Project
from e2e.cases import Case
from e2e.fetch import NODATA, redact

OUTPUTS = ("map.tif", "labels.geojson", "report.md")
PANEL = 360
WRONG = "#e00000"


def stage_times(run_root: Path) -> dict[str, float]:
    out: Counter = Counter()
    for r in read_jsonl(run_root / "timing.jsonl"):
        out[r["name"]] += r["t1"] - r["t0"]
    return {k: round(v, 1) for k, v in out.items()}


def jobs(run_root: Path) -> list[dict]:
    if not (run_root / "project.json").exists():
        return []
    out = []
    for it, kind, job in run_dirs(Project(run_root)).values():
        d = read_json(job / "result.json", {})
        calls = read_jsonl(job / "tools.jsonl")
        err = (job / "cc.err").read_text(errors="replace") if (job / "cc.err").exists() else ""
        out.append(
            {
                "iteration": it,
                "kind": kind,
                "id": job.name,
                "ok": bool(d.get("ok")),
                "attempts": d.get("attempts", 0),
                "wall_s": d.get("wall_s"),
                "note": d.get("note", ""),
                "premium_requests": d.get("premium_requests") or 0,
                "tools": dict(Counter(c["tool"] for c in calls)),
                "failed_calls": [
                    {"tool": c["tool"], "args": c.get("args")} for c in calls if not c.get("ok")
                ],
                "stderr_tail": "\n".join(err.strip().splitlines()[-3:]),
            }
        )
    return out


def truth_on_map(truth_path: Path, map_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """The map's class codes and the truth's majority class in each map cell."""
    with rasterio.open(map_path) as m, rasterio.open(truth_path) as t:
        pred = m.read(1)
        truth = np.full(pred.shape, NODATA, np.uint8)
        reproject(
            t.read(1),
            truth,
            src_transform=t.transform,
            src_crs=t.crs,
            src_nodata=NODATA,
            dst_transform=m.transform,
            dst_crs=m.crs,
            dst_nodata=NODATA,
            resampling=Resampling.mode,
        )
        return pred, truth, {"crs": m.crs, "transform": m.transform}


def map_scores(pred: np.ndarray, truth: np.ndarray, k: int) -> dict:
    ok = (pred != NODATA) & (truth != NODATA)
    y, p = truth[ok], pred[ok]
    present = sorted(set(np.unique(y).tolist()))
    per = f1_score(y, p, labels=list(range(k)), average=None, zero_division=0)
    return {
        "macro_f1": round(float(np.mean([per[c] for c in present])), 3) if present else None,
        "per_class_f1": [round(float(v), 3) for v in per],
        "accuracy": round(float((y == p).mean()), 3) if y.size else None,
        "classes_in_truth": present,
        "classes_in_map": sorted(set(np.unique(p).tolist())),
    }


def scored_labels(labels_path: Path, truth: np.ndarray, grid: dict) -> list[dict]:
    feats = read_json(labels_path, {}).get("features", [])
    out = []
    for f in feats:
        p = f["properties"]
        if p.get("dropped") or p.get("code", -1) < 0:
            continue
        lon, lat = f["geometry"]["coordinates"]
        xs, ys = warp_xy("EPSG:4326", grid["crs"], [lon], [lat])
        col, row = (~grid["transform"]) * (xs[0], ys[0])
        r, c = int(row), int(col)
        inside = 0 <= r < truth.shape[0] and 0 <= c < truth.shape[1]
        t = int(truth[r, c]) if inside else NODATA
        out.append({"row": r, "col": c, "code": p["code"], "truth": None if t == NODATA else t})
    return out


def paint(codes: np.ndarray, case: Case) -> Image.Image:
    lut = np.full((256, 3), 255, np.uint8)  # white for no data
    lut[: len(case.classes)] = render.palette(list(case.classes), list(case.colors))
    return Image.fromarray(lut[codes])


def true_color(imagery: Path) -> Image.Image:
    with rasterio.open(imagery) as src:
        tags = src.tags()
        if "bands" in tags and "times" in tags:  # a time-major stack: mid-season red, green, blue
            bands = json.loads(tags["bands"])
            t = len(json.loads(tags["times"])) // 2
            idx = [t * len(bands) + bands.index(b) + 1 for b in ("b04", "b03", "b02")]
        else:
            idx = [1, 2, 3]
        arr = src.read(idx).astype(np.float32)
    arr[arr <= 0] = np.nan
    return Image.fromarray(chips.to_rgb(arr))


def _fit(img: Image.Image, side: int) -> Image.Image:
    return img.resize((side, side), Image.Resampling.NEAREST)


def legend(d: ImageDraw.ImageDraw, x: int, y: int, case: Case) -> int:
    for name, color in zip(case.classes, case.colors):
        d.rectangle((x, y, x + 12, y + 12), fill=color, outline="black")
        d.text((x + 16, y), name, fill="black")
        x += 22 + int(d.textlength(name))
    return x


def draw_map(pred: np.ndarray, case: Case, path: Path) -> None:
    side = max(400, min(800, 4 * max(pred.shape)))
    out = Image.new("RGB", (side, side + 30), "white")
    out.paste(_fit(paint(pred, case), side), (0, 0))
    legend(ImageDraw.Draw(out), 6, side + 10, case)
    out.save(path)


def draw_overlay(
    imagery: Path, pred: np.ndarray, truth: np.ndarray, labels: list[dict], case: Case, path: Path
) -> None:
    """Imagery, map and truth; on the map and the truth, each label is a dot in its class color,
    ringed in red when the truth disagrees."""
    panels = [
        _fit(true_color(imagery), PANEL),
        _fit(paint(pred, case), PANEL),
        _fit(paint(truth, case), PANEL),
    ]
    sy, sx = PANEL / pred.shape[0], PANEL / pred.shape[1]
    for panel in panels[1:]:
        d = ImageDraw.Draw(panel)
        for lab in labels:
            y, x = (lab["row"] + 0.5) * sy, (lab["col"] + 0.5) * sx
            if lab["truth"] is not None and lab["truth"] != lab["code"]:
                d.ellipse((x - 8, y - 8, x + 8, y + 8), outline=WRONG, width=3)
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=case.colors[lab["code"]], outline="black")
    out = Image.new("RGB", (3 * PANEL + 20, PANEL + 44), "white")
    d = ImageDraw.Draw(out)
    for i, (p, title) in enumerate(zip(panels, ("imagery", "map + labels", "truth + labels"))):
        out.paste(p, (i * (PANEL + 10), 0))
        d.text((i * (PANEL + 10) + 4, PANEL + 6), title, fill="black")
    x = legend(d, 4, PANEL + 26, case) + 8
    d.ellipse((x, PANEL + 25, x + 14, PANEL + 39), outline=WRONG, width=3)
    d.text((x + 20, PANEL + 26), "label the truth disagrees with", fill="black")
    out.save(path)


def sas_leaks(folder: Path) -> list[str]:
    sas = os.environ.get("DIRA_E2E_SAS", "").lstrip("?")
    sig = next((p[4:] for p in sas.split("&") if p.startswith("sig=")), "")
    if not sig:
        return []
    hits = []
    for f in folder.rglob("*"):
        if f.is_file() and f.stat().st_size < 50_000_000:
            data = f.read_bytes()
            if sig.encode() in data:  # the SAS holds its sig
                hits.append(str(f.relative_to(folder)))
    return hits


def write(
    case: Case,
    run_root: Path,
    out_dir: Path,
    folder: Path,
    prog: dict,
    meta: dict,
    times: dict[str, float],
) -> dict:
    rep = folder / "report"
    rep.mkdir(exist_ok=True)
    js = jobs(run_root)
    errors = [str(prog["error"])] if prog.get("error") else []
    errors += [
        f"job {j['kind']}/{j['id']} failed: {j['note'] or j['stderr_tail'] or 'no answer'}"
        for j in js
        if not j["ok"]
    ]
    if not prog.get("finished") and not errors:
        errors.append(f"the run did not finish: stage {prog.get('stage')}")
    errors += [f"missing output {f}" for f in OUTPUTS if not (out_dir / f).exists()]
    scores: dict = {}
    labels: list[dict] = []
    if (out_dir / "map.tif").exists():
        pred, truth, grid = truth_on_map(folder / "truth" / "truth.tif", out_dir / "map.tif")
        scores = map_scores(pred, truth, len(case.classes))
        labels = scored_labels(out_dir / "labels.geojson", truth, grid)
        draw_map(pred, case, rep / f"{case.name}-map.png")
        imagery = folder / "data" / "imagery.tif"
        draw_overlay(imagery, pred, truth, labels, case, rep / f"{case.name}-overlay.png")
    scored = [lab for lab in labels if lab["truth"] is not None]
    right = sum(lab["truth"] == lab["code"] for lab in scored)
    acc = round(right / len(scored), 3) if scored else None
    got = {"labeling": acc or 0.0, "map_f1": scores.get("macro_f1") or 0.0}
    errors += [
        f"{k} {got[k]:.2f} is under its floor {v:.2f}"
        for k, v in meta["floors"].items()
        if got[k] < v
    ]
    stages = stage_times(run_root)
    total = sum(times.values())
    summary = {
        **meta,
        "ok": False,
        "errors": errors,
        "labeling": {
            "labels": len(labels),
            "scored": len(scored),
            "right": right,
            "accuracy": acc,
        },
        "map": scores,
        "latency_s": {k: round(v, 1) for k, v in times.items()} | {"total": round(total, 1)},
        "loop_stages_s": stages,
        "jobs": {
            "n": len(js),
            "ok": sum(j["ok"] for j in js),
            "failed": sum(not j["ok"] for j in js),
            "retried": sum(j["attempts"] > 1 for j in js),
            "premium_requests": sum(j["premium_requests"] for j in js),
        },
        "tool_calls": dict(sum((Counter(j["tools"]) for j in js), Counter())),
        "failed_tool_calls": [
            {"job": f"{j['kind']}/{j['id']}", **c} for j in js for c in j["failed_calls"]
        ],
        "job_list": js,
        "progress": {k: prog.get(k) for k in ("stage", "iterations_done", "reason", "error")},
    }
    summary = json.loads(redact(json.dumps(summary, default=str)))  # job notes, args, errors
    errors = summary["errors"]
    leaks = sas_leaks(folder)
    if leaks:
        errors.append(f"the SAS appears in {', '.join(leaks)}")
        for f in leaks:
            p = folder / f
            p.write_bytes(redact(p.read_text(errors="replace")).encode())
    summary["ok"] = not errors
    (rep / "summary.md").write_text(markdown(summary, case))
    (rep / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def one_line(s: dict) -> str:
    lab, f1 = s["labeling"], s["map"].get("macro_f1")
    acc = f"{lab['right']}/{lab['scored']} labels right" if lab["scored"] else "no labels scored"
    calls = sum(s["tool_calls"].values())
    return f"{acc} · map F1 {f1 if f1 is not None else '-'} · {calls} tool calls"


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.0f}%"


def markdown(s: dict, case: Case) -> str:
    lab, m, lat = s["labeling"], s["map"], s["latency_s"]
    img = os.environ.get("E2E_IMAGES_URL", ".")  # where the PNGs are published, in CI
    lines = [
        f"# {s['case']} · seed {s['seed']}",
        "",
        f"{s['source']} · {s['model']} {s['effort']} · {s['labelers']} labelers x {s['iters']} "
        "iterations",
        "",
        "| Result | |",
        "|---|---|",
        f"| Status | {'ok' if s['ok'] else '**FAILED**'} |",
        f"| Labeling accuracy | {lab['right']} / {lab['scored']} · {_pct(lab['accuracy'])} |",
        f"| Map macro-F1 | {m.get('macro_f1', '-')} |",
        f"| Floors | {', '.join(f'{k} {v}' for k, v in s['floors'].items()) or 'none'} |",
        f"| Map accuracy | {_pct(m.get('accuracy'))} |",
        f"| Premium requests | {s['jobs']['premium_requests']} |",
        "",
        f"![map]({img}/{s['case']}-map.png)",
        "",
        "## Map F1 by class",
        "",
        "| class | F1 | in truth | in map |",
        "|---|---|---|---|",
    ]
    for k, name in enumerate(case.classes):
        f1 = m.get("per_class_f1", [None] * len(case.classes))[k]
        lines.append(
            f"| {name} | {f1 if f1 is not None else '-'} | "
            f"{'yes' if k in m.get('classes_in_truth', []) else 'no'} | "
            f"{'yes' if k in m.get('classes_in_map', []) else 'no'} |"
        )
    lines += ["", "## Latency (s)", "", "| " + " | ".join(lat) + " |"]
    lines += ["|" + "---|" * len(lat), "| " + " | ".join(f"{v:.0f}" for v in lat.values()) + " |"]
    st = s["loop_stages_s"]
    if st:
        lines += ["", "Loop stages: " + ", ".join(f"{k} {v:.0f}" for k, v in st.items())]
    lines += ["", "## Jobs", "", "| iteration | kind | ok | failed | retried | slowest |"]
    lines += ["|---|---|---|---|---|---|"]
    groups: dict[tuple, list] = {}
    for j in s["job_list"]:
        groups.setdefault((j["iteration"], j["kind"]), []).append(j)
    for (it, kind), js in sorted(groups.items()):
        slow = max(js, key=lambda j: j["wall_s"] or 0)
        lines.append(
            f"| {it} | {kind} | {sum(j['ok'] for j in js)} | {sum(not j['ok'] for j in js)} | "
            f"{sum(j['attempts'] > 1 for j in js)} | {slow['id']} · {slow['wall_s'] or 0:.0f} s |"
        )
    calls = s["tool_calls"]
    lines += ["", "## Tool calls", "", ", ".join(f"{k} {v}" for k, v in sorted(calls.items()))]
    lines += [f"Failed: {len(s['failed_tool_calls'])}"]
    for c in s["failed_tool_calls"][:20]:
        lines.append(f"- {c['job']} `{c['tool']}` {json.dumps(c['args'])[:200]}")
    lines += ["", "## Errors", ""]
    lines += [f"- {e}" for e in s["errors"]] or ["None."]
    lines += ["", f"![overlay]({img}/{s['case']}-overlay.png)", ""]
    return "\n".join(lines)
