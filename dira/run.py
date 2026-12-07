# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import atexit
import importlib.util
import json
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dira import config, proc
from dira import labels as lab
from dira.agents import runner
from dira.core import Pipeline, _settled, read_json, write_atomic

if TYPE_CHECKING:
    import pandas as pd

FORMAT = 5
META = "run.json"
DONE = "done.json"
PROGRESS = "progress.json"
_PIPELINES: dict[tuple, Pipeline] = {}
_ASKS_LOCK = threading.Lock()
atexit.register(_PIPELINES.clear)


RESUMABLE = ("labelers", "max_iters", "name", "continue_from")
HISTORY = ("iteration", "n_labels", "changed", "mean_uncertainty")


def is_run(root: Path) -> bool:
    return (Path(root) / META).exists()


def import_module(path: Path):
    spec = importlib.util.spec_from_file_location("dira_pipeline", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dira_pipeline"] = mod
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)  # nosec B102
    return mod


def load_pipeline(cfg: config.Config, path: Path | None = None) -> Pipeline:
    path = path or cfg.pipeline_path
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: write it (see dira://contracts)")
    mod = import_module(path)
    build = getattr(mod, "build", None)
    if build is None:
        raise AttributeError(f"{path} defines no build(cfg)")
    pipeline = build(cfg)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"{path}: build(cfg) returned {type(pipeline).__name__}, not a Pipeline")
    return pipeline


class Run:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta = json.loads(_settled((self.root / META).read_text, "utf-8"))
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{self.root} uses an older run format: start a new run")
        self._asks: dict[int, int] = {}

    @classmethod
    def create(cls, root: Path, cfg: config.Config) -> Run:
        root = Path(root)
        if is_run(root):
            raise FileExistsError(f"run exists: {root}")
        c = load_pipeline(cfg)
        settings = config.settings_for(cfg)
        root.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": cfg.name,
            "project_dir": str(cfg.project_dir.resolve()),
            "image": str(cfg.image),
            "out_dir": str(cfg.out_dir.resolve()),
            "settings": settings,
            "iteration": 0,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "format": FORMAT,
            "unit_m": float(c.unit_m),
            "region": c.region.as_dict(),
            "classes": c.classes,
        }
        write_atomic(root / META, json.dumps(meta, indent=1))
        p = cls(root)
        p._snapshot(cfg)
        return p

    def _snapshot(self, cfg: config.Config) -> None:
        shutil.copyfile(cfg.pipeline_path, self.root / "pipeline.py")
        self.meta["config"] = json.loads(json.dumps(cfg.data, default=str))
        self.save()

    @property
    def snapshot(self) -> config.Config:
        return config.Config(self.project_dir, self.meta["config"])

    def drift(self, cfg: config.Config) -> list[str]:
        saved, live = self.snapshot.project, cfg.project
        keys = sorted((set(saved) | set(live)) - set(RESUMABLE))
        out = [k for k in keys if saved.get(k) != live.get(k)]
        if cfg.pipeline_path.read_bytes() != (self.root / "pipeline.py").read_bytes():
            out.append("pipeline.py")
        return out

    @property
    def project_dir(self) -> Path:
        return Path(self.meta["project_dir"])

    @property
    def pipeline(self) -> Pipeline:
        path = self.root / "pipeline.py"
        key = (str(self.root), path.stat().st_mtime_ns)
        if key not in _PIPELINES:
            _PIPELINES.clear()
            _PIPELINES[key] = load_pipeline(self.snapshot, path)
        return _PIPELINES[key]

    @property
    def settings(self) -> dict:
        return self.meta["settings"]

    def capabilities(self, role: str) -> tuple[str, ...]:
        return tuple(self.settings[f"{role}_capabilities"])

    @property
    def iteration(self) -> int:
        return int(self.meta["iteration"])

    def save(self) -> None:
        write_atomic(self.root / META, json.dumps(self.meta, indent=1))

    def it_dir(self, t: int | None = None) -> Path:
        d = self.root / "iterations" / f"{self.iteration if t is None else t:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def iterations(self) -> list[tuple[int, Path]]:
        dirs = sorted((self.root / "iterations").glob("[0-9]*"))
        return [(int(d.name), d) for d in dirs]

    @property
    def layout(self):
        encoder = self.pipeline.encoder
        if encoder is None:
            raise ValueError("the pipeline has no encoder: its run only labels")
        return encoder.layout

    @property
    def span(self) -> tuple[int, int, int, int]:
        return self.layout.span(self.pipeline.region)

    def site(self, lon: float, lat: float) -> tuple[float, float]:
        from dira.dataset import place

        if self.pipeline.makes_map:
            flat = self.layout.pixels(lon, lat)
            if flat[0] >= 0:
                return place(*self.layout.places(flat)[0])
        return place(lon, lat)

    def current_map(self, t: int | None = None):
        from dira import domain

        return domain.Map(self.it_dir(t), self.layout)

    def labels(self) -> pd.DataFrame:
        return lab.load(self.root / lab.FILE)

    @contextmanager
    def labels_lock(self) -> Iterator[None]:
        with proc.wait_lock(self.root / "labels.lock"):
            yield

    def ledger(self, entry: dict) -> None:
        with (self.root / "ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "iteration": self.iteration} | entry) + "\n")

    def progress(self, **fields: Any) -> dict:
        cur = self.read_progress()
        cur |= fields
        cur["iterations_done"] = len(self.finished())
        cur["t"] = round(time.time(), 3)
        write_atomic(self.root / PROGRESS, json.dumps(cur, indent=1))
        return cur

    def finished(self) -> set[int]:
        return {t for t, d in self.iterations() if (d / DONE).exists()}

    def read_progress(self) -> dict:
        try:
            return read_json(self.root / PROGRESS, {})
        except json.JSONDecodeError:
            return {}

    def history(self, *extra: str) -> list[dict]:
        from dira.train import SUMMARY

        rows = []
        for t, d in self.iterations():
            labeled, trained = read_json(d / "label_summary.json"), read_json(d / SUMMARY)
            if labeled is None and trained is None:
                continue
            labeled = labeled or {}
            row = {"iteration": t, "n_labels": labeled.get("total_labels")} | (trained or {})
            rows.append({k: row.get(k) for k in HISTORY} | {k: labeled.get(k) for k in extra})
        return rows

    def ledger_entries(self, iteration: int | None = None) -> list[dict]:
        entries = runner.read_jsonl(self.root / "ledger.jsonl")
        return [e for e in entries if iteration is None or e.get("iteration") == iteration]

    def accounted_jobs(self) -> set[str]:
        return {j for e in self.ledger_entries() for j in e.get("jobs", ())}

    def spent_usd(self, iteration: int | None = None) -> float:
        return sum(e.get("usd") or 0.0 for e in self.ledger_entries(iteration))

    def tokens(self, iteration: int | None = None) -> dict[str, int]:
        return runner.sum_tokens(e.get("tokens") for e in self.ledger_entries(iteration))

    def ledger_jobs(self, stage: str, results: dict[str, runner.AgentJobResult]) -> None:
        usd = sum(r.cost_usd or 0.0 for r in results.values())
        tokens = runner.sum_tokens(r.tokens for r in results.values())
        entry = {"stage": stage, "n": len(results), "usd": round(usd, 4), "tokens": tokens}
        self.ledger(entry | {"jobs": sorted(results)})

    def mapped(self) -> list[tuple[int, Path]]:
        from dira.domain import MAP

        return [(t, d) for t, d in self.iterations() if (d / MAP).exists()]

    def run_job(self, job: runner.Job, model: str | None = None) -> runner.AgentJobResult:
        from contextlib import nullcontext

        from dira.agents import runners, unit_server

        settings = self.settings
        bound = nullcontext()
        if job.mcp is not None:
            srv = unit_server.server_for(self)
            job.mcp = replace(job.mcp, url=srv.url)
            token = dict(job.mcp.headers)[unit_server.HEADER]
            bound = srv.bound(token, Path(job.run_dir).resolve())
        with bound as available_tools:
            if available_tools is not None:
                job.tools = tuple(name for name in job.tools if name in available_tools)
            return runner.run_job(
                job,
                runners.get(settings["runner"]),
                model=model or settings["model"],
                effort=settings["effort"],
                timeout_s=settings["timeout_s"],
            )

    def unit_job(
        self,
        prompt: str,
        run_dir: Path,
        schema: dict,
        tools: tuple[str, ...] = (),
        image: Path | None = None,
        web: bool = True,
    ) -> runner.Job:
        mcp = None
        if tools:
            import uuid

            from dira.agents import unit_server

            headers = ((unit_server.HEADER, uuid.uuid4().hex),)
            mcp = runner.McpSpec(url=unit_server.server_for(self).url, headers=headers)
        return runner.Job(prompt, run_dir, schema, mcp=mcp, tools=tools, image=image, web=web)

    def ask(self, prompt: str, schema: dict, image: Path | None = None) -> dict | None:
        t = self.iteration
        with _ASKS_LOCK:
            n = self._asks[t] = self._asks.get(t, -1) + 1
        run_dir = self.it_dir() / "runs" / "ask" / f"a{t}_{n:02d}"
        web = "web" in self.capabilities("sampler")
        res = self.run_job(self.unit_job(prompt, run_dir, schema, image=image, web=web))
        if run_dir.name not in self.accounted_jobs():
            self.ledger_jobs("ask", {run_dir.name: res})
        return res.data if res.ok else None

    def rng(self, salt: int = 0, t: int | None = None) -> np.random.Generator:
        it = self.iteration if t is None else int(t)
        return np.random.default_rng([int(self.settings["seed"]), it, salt])
