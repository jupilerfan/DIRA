# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run one end-to-end case on real imagery and report how it went."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dira import Box, config, runctl
from dira.core import read_json
from e2e import fetch, report
from e2e.cases import CASES, REFERENCE, Case

ROOT = Path(__file__).resolve().parents[1]


def write_project(case: Case, args, home: Path, name: str, imagery: Path) -> None:
    import rasterio

    with rasterio.open(imagery) as src:
        region = Box(src.crs, src.bounds).as_dict()
    config.save(
        home,
        project={
            "name": name,
            "imagery": [str(imagery)],
            "description": case.description,
            "classes": list(case.classes),
            "colors": list(case.colors),
            "unit_m": case.unit_m,
            "region": region,
            "labelers": args.labelers,
            "max_iters": args.iters,
        },
        runner={"name": args.runner, "labeler_model": args.model, "effort": args.effort},
        advanced={"early_stop": False, "timeout_s": args.job_timeout_s, "seed": args.seed},
    )
    brief = case.brief
    if args.shapes == "polygon":
        brief += (
            "\n# How to label\n\nLabel your pick with a polygon: outline the patch of one class "
            "that holds the red square, a few map pixels across. Draw no points.\n"
        )
    (home / config.BRIEF).write_text(brief, encoding="utf-8")
    shutil.copyfile(ROOT / case.pipeline, home / "pipeline.py")


def dira(*argv: str, env: dict, log: Path) -> subprocess.CompletedProcess:
    with log.open("a", encoding="utf-8") as f:
        f.write(f"$ dira {' '.join(argv)}\n")
        p = subprocess.run(
            [sys.executable, "-m", "dira.cli", *argv],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        f.write(p.stdout + "\n")
    return p


def wait(run_root: Path, budget_s: float, t0: float, env: dict, log: Path) -> dict:
    done = 0
    while True:
        running = runctl.locked(run_root)
        prog = read_json(run_root / "progress.json", {})
        if prog.get("iterations_done", 0) > done:
            done = prog["iterations_done"]
            print(f"iter   {done} done                         {time.time() - t0:5.0f} s")
        state = runctl.run_state(True, running, prog)
        if state == "crashed":
            return prog | {"error": "the run died without a final state"}
        if state != "running":
            return prog
        if time.time() - t0 > budget_s:
            dira("stop", env=env, log=log)
            return prog | {"error": f"time limit: the loop ran over {budget_s:.0f} s"}
        time.sleep(2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path, help="default: e2e-out/<case>-<seed>")
    ap.add_argument("--labelers", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--runner", choices=("copilot", "claude", "codex"), default="copilot")
    ap.add_argument("--model")
    ap.add_argument("--effort")
    ap.add_argument("--budget-s", type=float, default=300.0, help="time limit of the loop")
    ap.add_argument("--job-timeout-s", type=float)
    ap.add_argument("--fake", action="store_true", help="the tests' fake Copilot CLI")
    ap.add_argument("--shapes", choices=("point", "polygon"), default="point")
    ap.set_defaults(**REFERENCE)
    args = ap.parse_args()
    case = CASES[args.case]
    gated = not args.fake and all(getattr(args, k) == v for k, v in REFERENCE.items())
    name = f"{case.name}-{args.seed}" + ("-polygon" if args.shapes == "polygon" else "")
    out = (args.out or ROOT / "e2e-out" / name).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty: each run starts fresh")
    home = out / "dira"
    home.mkdir(parents=True)
    log = out / "report" / "commands.log"
    log.parent.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DIRA_E2E_")} | {
        "PYTHONPATH": str(ROOT / "examples"),
        "XDG_CONFIG_HOME": str(out / "xdg"),
        "DIRA_HOME": str(home),
    }
    if args.fake:
        from tests.fixtures import fake_cli

        (out / "fake").mkdir()
        fake_cli.install(
            out / "fake", env.__setitem__, FAKE_SHAPE=args.shapes, FAKE_ASK='{"tasks": []}'
        )
        args.model = ""

    times: dict[str, float] = {}
    t0 = time.time()
    meta = fetch.crop(case, out)
    times["fetch"] = time.time() - t0
    meta |= {
        "case": case.name,
        "seed": args.seed,
        "runner": args.runner,
        "model": args.model or "fake",
        "effort": args.effort,
        "labelers": args.labelers,
        "iters": args.iters,
        "shapes": args.shapes,
        "floors": case.floors if gated else {},
    }
    print(f"box    {case.source} {(case.box[2] - case.box[0]) / 1000:.1f} km   seed {args.seed}")
    print(f"fetch  stack + truth windows from blob     {times['fetch']:5.0f} s")

    write_project(case, args, home, name, out / "data" / "imagery.tif")
    t = time.time()
    p = dira("check", env=env, log=log)
    times["check"] = time.time() - t
    prog: dict = {}
    if p.returncode:
        prog = {"error": f"dira check failed: {p.stdout.strip()[-500:]}"}
        print("check  FAILED")
    else:
        print(f"check  ok                                  {times['check']:5.0f} s")
        t = time.time()
        p = dira("run", "--detach", env=env, log=log)
        if p.returncode:
            prog = {"error": f"dira run failed to start: {p.stdout.strip()[-500:]}"}
        else:
            try:
                prog = wait(home / "runs" / name, args.budget_s, t, env, log)
            except KeyboardInterrupt:
                dira("stop", env=env, log=log)
                raise
        times["loop"] = time.time() - t

    summary = report.write(case, home / "runs" / name, home / "out" / name, out, prog, meta, times)
    print(f"report {report.one_line(summary)}")
    state = "done" if summary["ok"] else "FAILED"
    print(f"{state}   {summary['latency_s']['total']:.0f} s → {out}")
    for e in summary["errors"]:
        print(f"  error: {e}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
