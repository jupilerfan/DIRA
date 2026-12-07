# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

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

from dira import labels as lab
from dira import render
from dira.agents.runner import read_jsonl
from dira.core import palette, read_json
from dira.run import is_run
from e2e.cases import Case
from e2e.fetch import NODATA, redact

OUTPUTS = ("map.tif", "labels.parquet", "report.md")
PANEL = 360
WRONG = "#e00000"


def jobs(run_root: Path) -> list[dict]:
    if not is_run(run_root):
        return []
    out = []
    for job in sorted(run_root.glob("iterations/*/runs/*/*")):
        it, kind = int(job.parents[2].name), job.parent.name
        d = read_json(job / "result.json", {})
        calls = read_jsonl(job / "tools.jsonl")
        err = (
            (job / "cc.err").read_text(errors="replace", encoding="utf-8")
            if (job / "cc.err").exists()
            else ""
        )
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


def scored_labels(labels_path: Path, truth: np.ndarray, grid: dict, case: Case) -> list[dict]:
    rows = lab.labeled(lab.load(labels_path), list(case.classes))
    if not len(rows):
        return []
    centers = [g.centroid for g in rows["geometry"]]
    xs, ys = warp_xy("EPSG:4326", grid["crs"], [c.x for c in centers], [c.y for c in centers])
    cols, rws = (~grid["transform"]) * (np.asarray(xs), np.asarray(ys))
    out = []
    for r, k, code, geom in zip(rws.astype(int), cols.astype(int), rows["code"], rows["geometry"]):
        inside = 0 <= r < truth.shape[0] and 0 <= k < truth.shape[1]
        t = int(truth[r, k]) if inside else NODATA
        shape = geom.geom_type.lower()
        out.append(
            {
                "row": int(r),
                "col": int(k),
                "code": int(code),
                "truth": None if t == NODATA else t,
                "shape": shape,
            }
        )
    return out


def paint(codes: np.ndarray, case: Case) -> Image.Image:
    lut = np.full((256, 3), 255, np.uint8)
    lut[: len(case.classes)] = palette(list(case.classes), list(case.colors))
    return Image.fromarray(lut[codes])


def true_color(imagery: Path, case: Case) -> Image.Image:
    with rasterio.open(imagery) as src:
        tags = src.tags()
        if case.true_color:
            bands = json.loads(tags["bands"])
            t = len(json.loads(tags["time_labels"])) // 2
            idx = [t * len(bands) + bands.index(b) + 1 for b in case.true_color]
        else:
            idx = [1, 2, 3]
        arr = src.read(idx).astype(np.float32)
    arr[arr <= 0] = np.nan
    return Image.fromarray(render.to_rgb(arr))


def _fit(img: Image.Image, side: int) -> Image.Image:
    return img.resize((side, side), Image.Resampling.NEAREST)


def legend(d: ImageDraw.ImageDraw, x: int, y: int, case: Case) -> int:
    for name, color in zip(case.classes, case.colors):
        d.rectangle((x, y, x + 12, y + 12), fill=color, outline="black")
        d.text((x + 16, y), name, fill="black")
        x += 22 + int(d.textlength(name))
    return x


def draw_overlay(
    imagery: Path, pred: np.ndarray, truth: np.ndarray, labels: list[dict], case: Case, path: Path
) -> None:
    panels = [
        _fit(true_color(imagery, case), PANEL),
        _fit(paint(pred, case), PANEL),
        _fit(paint(truth, case), PANEL),
    ]
    sy, sx = PANEL / pred.shape[0], PANEL / pred.shape[1]
    for panel in panels[1:]:
        d = ImageDraw.Draw(panel)
        for one in labels:
            y, x = (one["row"] + 0.5) * sy, (one["col"] + 0.5) * sx
            if one["truth"] is not None and one["truth"] != one["code"]:
                d.ellipse((x - 8, y - 8, x + 8, y + 8), outline=WRONG, width=3)
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=case.colors[one["code"]], outline="black")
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
            if sig.encode() in data:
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
        labels = scored_labels(out_dir / "labels.parquet", truth, grid, case)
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
    summary = json.loads(redact(json.dumps(summary, default=str)))
    errors = summary["errors"]
    leaks = sas_leaks(folder)
    if leaks:
        errors.append(f"the SAS appears in {', '.join(leaks)}")
        for f in leaks:
            p = folder / f
            p.write_bytes(redact(p.read_text(errors="replace", encoding="utf-8")).encode())
    summary["ok"] = not errors
    (rep / "summary.md").write_text(markdown(summary, case), encoding="utf-8")
    (rep / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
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
    lines += ["", "## Errors", ""]
    lines += [f"- {e}" for e in s["errors"]] or ["None."]
    lines += ["", f"![overlay]({s['case']}-overlay.png)", ""]
    return "\n".join(lines)
