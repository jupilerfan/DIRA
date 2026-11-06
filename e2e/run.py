# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run one end-to-end case on real imagery: cut a fixed box from the staged case data, write a
DIRA project for it, run the loop with the `dira` CLI as a user would, and report.

    python -m e2e.run chesapeake                     # needs DIRA_E2E_BLOB and DIRA_E2E_SAS
    python -m e2e.run cdl --fake                     # the tests' fake CLI: no model calls

Exit 1 when the run crashes, a job fails, an output is missing or time runs out, and when a
reference run (the default seed and settings) scores under the case's floors."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dira import config, runctl
from e2e import fetch, report
from e2e.cases import CASES, SEED, Case

ROOT = Path(__file__).resolve().parents[1]


def write_project(case: Case, args, home: Path, name: str, imagery: Path) -> None:
    config.save(
        home,
        project={
            "name": name,
            "imagery": [str(imagery)],
            "description": case.description,
            "classes": list(case.classes),
            "colors": list(case.colors),
            "unit_m": case.unit_m,
            "labelers": args.labelers,
            "max_iters": args.iters,
        },
        runner={"name": "copilot", "labeler_model": args.model, "effort": args.effort},
        advanced={"early_stop": False, "timeout_s": args.job_timeout_s, "seed": args.seed},
    )
    (home / config.BRIEF).write_text(case.brief)
    shutil.copyfile(ROOT / case.pipeline, home / "pipeline.py")


def dira(*argv: str, env: dict, log: Path) -> subprocess.CompletedProcess:
    with log.open("a") as f:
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


def progress(run_root: Path) -> dict:
    try:
        return json.loads((run_root / "progress.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def ended(prog: dict) -> bool:
    return bool(prog.get("finished") or prog.get("stopped") or prog.get("error"))


def wait(run_root: Path, budget_s: float, t0: float, env: dict, log: Path) -> dict:
    """Wait for the run to end; stop it when `budget_s` has passed since `t0`."""
    done = 0
    while True:
        prog = progress(run_root)
        if prog.get("iterations_done", 0) > done:
            done = prog["iterations_done"]
            print(f"iter   {done} done                         {time.time() - t0:5.0f} s")
        if ended(prog):
            return prog
        if time.time() - t0 > 10 and not runctl.live(run_root):
            prog = progress(run_root)  # it may have finished since the read above
            return prog if ended(prog) else prog | {"error": "the run died without a final state"}
        if time.time() - t0 > budget_s:
            dira("stop", env=env, log=log)
            return prog | {"error": f"time limit: the loop ran over {budget_s:.0f} s"}
        time.sleep(2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--seed", type=int, default=SEED, help="another box, and no quality floors")
    ap.add_argument("--out", type=Path, help="default: e2e-out/<case>-<seed>")
    ap.add_argument("--labelers", type=int, default=12)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--model", default="claude-sonnet-5.5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--budget-s", type=float, default=300.0, help="time limit of the loop")
    ap.add_argument("--job-timeout-s", type=float, default=90.0)
    ap.add_argument("--fake", action="store_true", help="the tests' fake Copilot CLI")
    args = ap.parse_args()
    case = CASES[args.case]
    seed = args.seed
    gated = not args.fake and all(
        getattr(args, k) == ap.get_default(k)
        for k in ("seed", "labelers", "iters", "model", "effort", "job_timeout_s")
    )
    name = f"{case.name}-{seed}"
    out = (args.out or ROOT / "e2e-out" / name).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty: each run starts fresh")
    home = out / "dira"
    home.mkdir(parents=True)
    log = out / "report" / "commands.log"
    log.parent.mkdir(parents=True)
    # the run and its labelers never get the blob credentials: the imagery is local by then
    env = {k: v for k, v in os.environ.items() if not k.startswith("DIRA_E2E_")} | {
        "PYTHONPATH": str(ROOT / "examples"),
        "XDG_CONFIG_HOME": str(out / "xdg"),  # never the machine's ~/.config/dira
        "DIRA_HOME": str(home),
    }
    if args.fake:
        from tests.fixtures import fake_cli

        (out / "fake").mkdir()
        fake_cli.install(out / "fake", env.__setitem__)
        args.model = ""

    times: dict[str, float] = {}
    t0 = time.time()
    source, box = fetch.pick_box(case, seed)
    meta = fetch.crop(case, source, box, out)
    times["fetch"] = time.time() - t0
    meta |= {
        "case": case.name,
        "seed": seed,
        "model": args.model or "fake",
        "effort": args.effort,
        "labelers": args.labelers,
        "iters": args.iters,
        "floors": case.floors if gated else {},
    }
    print(f"box    {source} {case.box_m / 1000:.1f} km   seed {seed}")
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
            except KeyboardInterrupt:  # the run and its CLI jobs live in their own sessions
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
