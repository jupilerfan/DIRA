# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run one use case of the DIRA paper on real imagery, in light mode."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from dira import Box, config, runctl
from dira.core import read_json
from examples import score
from examples.cases import CASES, DATA_URL, Case

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dira" / "examples"
LABELERS, ITERS = 12, 2


def fetch(case: Case) -> Path:
    folder = CACHE / f"{case.name}-{case.sha256[:12]}"
    if folder.exists():
        return folder
    CACHE.mkdir(parents=True, exist_ok=True)
    part = CACHE / f"{case.name}.zip.part"
    url = f"{DATA_URL}/{case.name}.zip"
    print(f"data   downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:  # nosec B310: a fixed https URL
        shutil.copyfileobj(r, f)
    with part.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != case.sha256:
        part.unlink()
        sys.exit(f"{url} has sha256 {digest}, not {case.sha256}")
    tmp = CACHE / f"{folder.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(part) as z:
        z.extractall(tmp)
    (tmp / case.name).rename(folder)
    shutil.rmtree(tmp)
    part.unlink()
    return folder


def region(paths: list[Path]) -> dict:
    import rasterio

    bounds, crs = [], None
    for p in paths:
        with rasterio.open(p) as src:
            crs = crs or src.crs
            bounds.append(src.bounds)
    w, s = min(b.left for b in bounds), min(b.bottom for b in bounds)
    e, n = max(b.right for b in bounds), max(b.top for b in bounds)
    return Box(crs, (w, s, e, n)).as_dict()


def write_project(info: dict, group: dict, folder: Path, home: Path, name: str, args) -> int:
    kind = info["kind"]
    classes = group.get("classes", info["classes"])
    colors = dict(zip(info["classes"], info["colors"]))
    imagery = [
        folder / p
        for p in ([group["imagery"]] if isinstance(group["imagery"], str) else group["imagery"])
    ]
    if kind == "sites":
        labelers, iters = len(score.features(folder / group["sites"])), 1
        case = {"sites": str(folder / group["sites"])}
        box = region(imagery)
    else:
        labelers, iters = LABELERS, ITERS
        case = {"features": str(folder / group["features"])} if group.get("features") else {}
        box = region([folder / group.get("features", group["truth"])])
    config.save(
        home,
        project={
            "name": name,
            "imagery": [str(p) for p in imagery],
            "description": info["description"],
            "classes": classes,
            "colors": [colors[c] for c in classes],
            "unit_m": info["unit_m"],
            "region": box,
            "labelers": labelers,
            "max_iters": iters,
        },
        runner={"name": args.runner, "labeler_model": args.model, "effort": args.effort},
        advanced={"early_stop": False, "timeout_s": args.job_timeout_s, "seed": args.seed},
        case=case,
    )
    (home / config.BRIEF).write_text(
        (folder / group.get("brief", "brief.md")).read_text(encoding="utf-8"), encoding="utf-8"
    )
    shutil.copyfile(ROOT / "examples" / "pipelines" / f"{kind}.py", home / "pipeline.py")
    return labelers * iters


def dira(*argv: str, env: dict, log: Path) -> subprocess.CompletedProcess:
    p = subprocess.run(
        [sys.executable, "-m", "dira.cli", *argv],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    with log.open("a", encoding="utf-8") as f:
        f.write(f"$ dira {' '.join(argv)}\n{p.stdout}\n")
    return p


def wait(runs: dict[str, dict], budget_s: float, t0: float, log: Path) -> None:
    done: dict[str, int] = {}
    while True:
        live = 0
        for name, r in runs.items():
            if "finished" in r or "error" in r:
                continue
            running = runctl.locked(r["root"])
            prog = read_json(r["root"] / "progress.json", {})
            if prog.get("iterations_done", 0) > done.get(name, 0):
                done[name] = prog["iterations_done"]
                print(f"iter   {name} {done[name]} done                 {time.time() - t0:5.0f} s")
            state = runctl.run_state(True, running, prog)
            if state == "crashed":
                r |= prog | {"error": "the run died without a final state"}
            elif state != "running":
                r |= prog | {"finished": prog.get("finished", False)}
            elif time.time() - t0 > budget_s:
                dira("stop", env=r["env"], log=log)
                r |= prog | {"error": f"time limit: the run went over {budget_s:.0f} s"}
            else:
                live += 1
        if not live:
            return
        time.sleep(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", nargs="?", choices=sorted(CASES))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, help="default: examples-out/<case>-<seed>")
    ap.add_argument("--data", type=Path, help="an unzipped case folder instead of the download")
    ap.add_argument("--runner", choices=("copilot", "claude", "codex"), default="copilot")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--job-timeout-s", type=float, default=1200.0)
    ap.add_argument("--budget-s", type=float, default=3600.0, help="time limit of each run")
    args = ap.parse_args(argv)
    if not args.case:
        print(f"{'case':15} {'task':38} {'paper':>6}")
        for c in CASES.values():
            print(f"{c.name:15} {c.task:38} {c.paper:6.3f}")
        return 0
    case = CASES[args.case]
    out = (args.out or ROOT / "examples-out" / f"{case.name}-{args.seed}").resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty: each run starts fresh")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "commands.log"
    t0 = time.time()
    folder = args.data.resolve() if args.data else fetch(case)
    info = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    print(f"data   {case.name} {folder}   {time.time() - t0:5.0f} s")
    path = [str(ROOT / "examples"), os.environ.get("PYTHONPATH", "")]
    base = dict(os.environ) | {"PYTHONPATH": os.pathsep.join(filter(None, path))}
    runs: dict[str, dict] = {}
    jobs = 0
    try:
        for g in info["groups"]:
            name = (
                f"{case.name}-{g['name']}-{args.seed}"
                if len(info["groups"]) > 1
                else f"{case.name}-{args.seed}"
            )
            home = out / g["name"] / "dira"
            jobs += write_project(info, g, folder, home, name, args)
            env = base | {"XDG_CONFIG_HOME": str(out / "xdg"), "DIRA_HOME": str(home)}
            runs[g["name"]] = {"root": home / "runs" / name, "out": home / "out" / name, "env": env}
            p = dira("check", env=env, log=log)
            if p.returncode:
                runs[g["name"]]["error"] = f"dira check failed: {p.stdout.strip()[-500:]}"
                continue
            p = dira("run", env=env, log=log)
            if p.returncode:
                runs[g["name"]]["error"] = f"dira run failed to start: {p.stdout.strip()[-500:]}"
        who = f"{args.runner} {args.model} {args.effort}"
        print(f"run    {len(runs)} run(s), {jobs} labeling jobs, {who}")
        wait(runs, args.budget_s, time.time(), log)
    except KeyboardInterrupt:
        for r in runs.values():
            dira("stop", env=r["env"], log=log)
        raise
    meta = {
        "seed": args.seed,
        "runner": args.runner,
        "model": args.model,
        "effort": args.effort,
        "size": f"{jobs} labeling jobs",
        "minutes": (time.time() - t0) / 60,
    }
    s = score.write(case, info, folder, runs, out, meta)
    got = "-" if s["score"] is None else f"{s['score']:.3f}"
    print(f"score  {case.metric} {got}  paper {case.paper:.3f}")
    cost = f"${s['jobs']['cost_usd']:.2f}"
    print(f"done   {meta['minutes']:.0f} min · {cost} · {out / 'report' / 'summary.md'}")
    for e in s["errors"]:
        print(f"  error: {e}")
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
