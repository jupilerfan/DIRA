# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""On-disk run state: dira/runs/<name>/ with labels, cached features, iterations, ledger."""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dira import config, memory, pipelinefile, practice, read, spatial
from dira.agents import runner
from dira.core import Pipeline, part_path, read_json, write_atomic

if TYPE_CHECKING:
    import pandas as pd

    from dira.memory import Memory

# every tool a labeler's unit server may serve (`agents.unit_server`); a run's `[ablation]`
# section can keep some back (`Project.labeler_tools`); the judge sees its panels only
LABELER_TOOLS = (*read.TOOL_NAMES, *memory.TOOLS, *spatial.TOOLS, *practice.TOOLS)
LABEL_COLUMNS = ["unit", "label", "confidence", "reason", "iteration", "dropped", "job", "answer"]
LABEL_DTYPES = ["int64", "int64", "object", "object", "int64", "bool", "object", "object"]
PROGRESS = "progress.json"
# ablation switches that runs created before them lack, at the value those runs had
LEGACY_ABLATION = {"web": False, "at": False, "practice": False}
# constants that runs created before them lack
LEGACY = {
    "iters_per_epoch": 1,
    "transport": "acp",
    "early_stop": True,
    "ablation": config.ABLATION | LEGACY_ABLATION,
    "max_tiles": 0,
    "cache_gb": 0.0,
    "keep_maps": 0,
}
_PIPELINES: dict[tuple, Pipeline] = {}
# drop the cached cases before interpreter teardown: a dataset's GDAL objects must not outlive
# rasterio's own cleanup (they raise in their finalizers otherwise)
atexit.register(_PIPELINES.clear)


# project keys a resume may change (loop bounds and text), plus `seed_from`, consumed at create
RESUMABLE = (
    "labelers",
    "max_iters",
    "iters_per_epoch",
    "budget_usd",
    "brief",
    "name",
    "seed_from",
    "continue_from",
    "cache_gb",
    "keep_maps",
)
RETIRED = ("domain",)  # project keys a run no longer reads: ignored when comparing settings


def load_pipeline(project: Project) -> Pipeline:
    """The run's pipeline from the snapshot of pipeline.py and config.toml taken when the run was
    created, so later edits to the project's files never change what saved labels and
    features mean."""
    path = project.root / "pipeline.py"
    pipelinefile.require(path)
    key = (str(project.root), path.stat().st_mtime_ns)
    if key not in _PIPELINES:
        _PIPELINES.clear()
        pipeline = pipelinefile.load_pipeline(project.snapshot, path)
        saved = project.meta.get("grid")
        if saved and pipeline.dataset.grid_spec() != saved:  # ty: ignore[unresolved-attribute]
            raise ValueError(
                f"the tiles' grid moved from {saved}: pass grid= from the run's project.json"
            )
        _PIPELINES[key] = pipeline
    return _PIPELINES[key]


def timed(fn: Callable[[Project], dict], name: str) -> Callable[[Project], dict]:
    """A stage that records its wall-clock span in the project's timing.jsonl."""

    @wraps(fn)
    def wrapper(project: Project) -> dict:
        t, t0 = project.iteration, time.time()
        try:
            return fn(project)
        finally:
            project.timing(name, t, t0)

    return wrapper


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta = config.renamed(json.loads((self.root / "project.json").read_text()))
        self._features: Any = None

    @classmethod
    def create(cls, root: Path, cfg: config.Config) -> Project:
        root = Path(root)
        if (root / "project.json").exists():
            raise FileExistsError(f"project exists: {root}")
        c = pipelinefile.load_pipeline(cfg)
        k = config.constants_for(cfg, c.unit_m)
        n_blocks = c.dataset.n_blocks
        bad = sorted(x for x in k["ablation"]["holdout_blocks"] if not 0 <= x < n_blocks)
        if bad:
            raise ValueError(
                f"holdout_blocks not on the grid of {c.dataset.n_blocks} blocks: {bad[:5]}"
            )
        root.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": cfg.name,
            "project_dir": str(cfg.project_dir.resolve()),
            "image": str(cfg.image),
            "out_dir": str(cfg.out_dir.resolve()),
            "constants": k,
            "active_blocks": [],
            "iteration": 0,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_units": c.n_units,
            "n_blocks": c.dataset.n_blocks,
            "side": int(c.dataset.side),
            "unit_m": float(c.unit_m),
            "classes": c.classes,
        }
        if c.dataset.tiled:
            meta |= {"tiled": True, "grid": c.dataset.grid_spec()}  # ty: ignore[unresolved-attribute]
        write_atomic(root / "project.json", json.dumps(meta, indent=1))
        p = cls(root)
        p._snapshot(cfg)
        return p

    def _snapshot(self, cfg: config.Config) -> None:
        shutil.copyfile(cfg.pipeline_path, self.root / "pipeline.py")
        self.meta["config"] = json.loads(json.dumps(cfg.data, default=str))
        self.save()

    @property
    def snapshot(self) -> config.Config:
        """The config this run was created with. A run from before snapshots takes the live
        files once, so its labels stop following them too."""
        if "config" not in self.meta:
            self._snapshot(config.load(self.project_dir))
        return config.Config(self.project_dir, self.meta["config"])

    def drift(self, cfg: config.Config) -> list[str]:
        """What the live `cfg` and pipeline.py change about this run's pipeline: every project
        setting but the loop constants, and the pipeline file itself."""
        saved, live = self.snapshot.project, cfg.project
        keys = sorted((set(saved) | set(live)) - set(RESUMABLE) - set(RETIRED))
        out = [k for k in keys if saved.get(k) != live.get(k)]
        if config.ablation_for(self.snapshot) != config.ablation_for(cfg):
            out.append("ablation")
        if cfg.pipeline_path.read_bytes() != (self.root / "pipeline.py").read_bytes():
            out.append("pipeline.py")
        return out

    @property
    def project_dir(self) -> Path:
        return Path(self.meta["project_dir"])

    @property
    def pipeline(self) -> Pipeline:
        return load_pipeline(self)

    @property
    def k(self) -> dict:
        return LEGACY | self.meta["constants"]

    @property
    def ablation(self) -> dict:
        """The run's `[ablation]` switches, frozen at creation (`dira.config.ABLATION`)."""
        return LEGACY_ABLATION | self.k["ablation"]

    @property
    def web(self) -> bool:
        """Whether this run's agents may search and fetch the web."""
        return bool(self.ablation["web"])

    @property
    def judged(self) -> bool:
        """A judge reviews this run's map once per epoch and posts explore tasks: the cadence is
        on and a `JudgeSampler` is in the pipeline."""
        from dira.samplers.judge import JudgeSampler

        return int(self.k["iters_per_epoch"]) > 0 and any(
            isinstance(s, JudgeSampler) for s in self.pipeline.samplers
        )

    @property
    def holdout(self) -> set[int]:
        """Blocks the loop never samples; the map still covers them."""
        return {int(c) for c in self.ablation["holdout_blocks"]}

    @property
    def train_blocks(self) -> list[int]:
        held = self.holdout
        return [c for c in self.pipeline.block_ids if c not in held]

    @property
    def tiled(self) -> bool:
        """A run on a tiled grid: it maps, samples and judges its domain only."""
        return bool(self.meta.get("tiled"))

    def domain_tiles(self) -> list[str]:
        """The tiles a tiled run maps this iteration, at most `max_tiles` of the arrived ones (0:
        all): a tile holding each label not dropped (abstentions too), past the cap if need be,
        then the last iteration's tiles, then the rest in a fixed shuffled order. The seed
        iteration keeps to whole tiles (the area clips none of them) while any has arrived."""
        import hashlib

        from dira import domain
        from dira.tiles import as_tiled

        ds = as_tiled(self.pipeline.dataset)
        arrived = (self.iteration == 0 and ds.arrived_tiles(full=True)) or ds.arrived_tiles()
        cap = int(self.k["max_tiles"])
        if not cap:
            return arrived
        df = self.labels()
        kept = df.loc[~df["dropped"].astype(bool)]
        units = kept["unit"].to_numpy(dtype=np.int64)
        out = ds.tiles_at(units) if len(units) else []
        last = domain.tiles(self.it_dir(self.iteration - 1)) if self.iteration else None
        seed = self.k["seed"]
        ok = set(arrived) - set(out)
        free = max(cap - len(out), 0)
        rest = sorted(
            arrived,
            key=lambda t: hashlib.sha1(f"{seed}:{t}".encode(), usedforsecurity=False).digest(),
        )
        sig = ds.signatures()
        if not sig:
            extra = [t for t in dict.fromkeys([*(last or []), *rest]) if t in ok]
            return out + extra[:free]
        # half the room for last round's tiles, the rest ranked by signature (then the tiles
        # with none, in the fixed order)
        from collections import Counter, defaultdict

        from dira import tilerank

        stay = [t for t in (last or []) if t in ok][: free // 2]
        held = set(stay)
        labeled: defaultdict[str, Counter] = defaultdict(Counter)
        for tile, cls in zip(ds.tile_of(units), kept["label"].astype(int)):
            if tile is not None and cls >= 0:  # abstentions say nothing of a class
                labeled[tile][str(cls)] += 1
        pool = [t for t in arrived if t in sig and t not in held and t in ok]
        pool += [t for t in labeled if t in sig and t not in ok]
        vectors = np.array([sig[t] for t in pool], dtype=np.float32)
        picked = tilerank.rank(pool, vectors, free - len(stay), dict(labeled), seed)
        unsigned = [t for t in rest if t in ok and t not in sig and t not in held]
        return out + stay + (picked + unsigned)[: free - len(stay)]

    def domain_units(self, tiles: list[str] | None = None) -> np.ndarray:
        """A tiled run's units: every valid unit of `tiles` (this iteration's domain tiles by
        default), whole, and of the held-out blocks."""
        from dira.tiles import as_tiled

        ds = as_tiled(self.pipeline.dataset)
        units = ds.units_of_tiles(self.domain_tiles() if tiles is None else tiles)
        return np.union1d(units, ds.units_in(sorted(self.holdout)))

    def candidates(self) -> np.ndarray:
        """Units a sampler may pick from: the valid units outside the held-out blocks; on a
        tiled grid those of this iteration's domain."""
        if not self.tiled:
            return self.pipeline.units_in(self.train_blocks)
        from dira.domain import DOMAIN

        path = self.it_dir() / DOMAIN
        from dira.tiles import as_tiled

        units = np.load(path) if path.exists() else self.domain_units()
        held = np.array(sorted(self.holdout), dtype=np.int64)
        return units[~np.isin(as_tiled(self.pipeline.dataset).block_of(units), held)]

    def labeler_tools(self) -> tuple[str, ...]:
        """What this run's labelers may call: nothing when `tools` is off (each gets one fixed
        image of its site), else `read`, the memory tools, the review tool and the practice
        tools (with a pipeline `Practice`) as the ablation keeps them, in `LABELER_TOOLS` order."""
        a = self.ablation
        if not a["tools"]:
            return ()
        keep = {"read", "read_memory", "claim_task"}
        if a["notes"]:
            keep.add("write_memory")
        if a["mistakes"]:
            keep.add("review_mistake")
        if a["practice"] and self.pipeline.practice is not None:
            keep |= set(practice.TOOLS)
        return tuple(t for t in LABELER_TOOLS if t in keep)

    def memory(self) -> Memory:
        """The run's spatial memory, rendering notes and history as the ablation allows."""
        a = self.ablation
        return memory.Memory(self.root, notes=a["notes"], history=a["history"])

    @property
    def iteration(self) -> int:
        return int(self.meta["iteration"])

    def save(self) -> None:
        write_atomic(self.root / "project.json", json.dumps(self.meta, indent=1))

    def it_dir(self, t: int | None = None) -> Path:
        d = self.root / "iterations" / f"{self.iteration if t is None else t:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def iterations(self) -> list[tuple[int, Path]]:
        dirs = sorted((self.root / "iterations").glob("[0-9]*"))
        return [(int(d.name), d) for d in dirs]

    def features(self) -> Any:
        if self._features is not None:
            return self._features
        if self.tiled:
            from dira.tiles import FeatureStore

            ds = self.pipeline.dataset
            blocks = self.snapshot.cache_dir / "blocks"
            cap = int(self.k["cache_gb"] * 1e9)
            store = FeatureStore(ds, self.pipeline.encoder, blocks, max_bytes=cap)
            self._features = store
            return store
        path = self.root / "features.npy"
        if path.exists():
            self._features = np.load(path, mmap_mode="r")
            return self._features
        X = self.pipeline.encoder.encode_all()
        if not isinstance(X, np.memmap):  # an encoder without its own cache: keep one in the run
            np.save(path, np.asarray(X, dtype=np.float32))
            X = np.load(path, mmap_mode="r")
        self._features = X
        return X

    def labels(self) -> pd.DataFrame:
        import pandas as pd

        path = self.root / "labels.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            for c, t in zip(LABEL_COLUMNS, LABEL_DTYPES):
                if c not in df:
                    df[c] = pd.Series(dtype=t)
            return df
        cols = {c: pd.Series(dtype=t) for c, t in zip(LABEL_COLUMNS, LABEL_DTYPES)}
        return pd.DataFrame(cols)

    def write_labels(self, df: pd.DataFrame) -> None:
        tmp = part_path(self.root / "labels.parquet")
        for c in LABEL_COLUMNS:
            if c not in df:
                df[c] = None
        df[LABEL_COLUMNS].reset_index(drop=True).to_parquet(tmp, index=False)
        os.replace(tmp, self.root / "labels.parquet")

    @contextmanager
    def labels_lock(self) -> Iterator[None]:
        """Held around every read-modify-write of labels.parquet, so a user's edit made while a
        wave runs is neither lost nor overwritten."""
        with (self.root / "labels.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def edit_labels(self, fn: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
        with self.labels_lock():
            self.write_labels(fn(self.labels()))

    def active_labels(self) -> pd.DataFrame:
        df = self.labels()
        return df[(~df["dropped"]) & (df["label"] >= 0)]

    def ledger(self, entry: dict) -> None:
        with (self.root / "ledger.jsonl").open("a") as f:
            f.write(json.dumps({"t": time.time(), "iteration": self.iteration} | entry) + "\n")

    def timing(self, name: str, iteration: int, t0: float, **extra) -> None:
        t1 = round(time.time(), 3)
        rec = {"name": name, "iteration": iteration, "t0": round(t0, 3), "t1": t1}
        with (self.root / "timing.jsonl").open("a") as f:
            f.write(json.dumps(rec | extra) + "\n")

    def progress(self, **fields: Any) -> dict:
        """Merge `fields` into progress.json, the file `status` polls; counts the finished
        iterations (those with a next.json) every time."""
        cur = self.read_progress()
        cur |= fields
        cur["iterations_done"] = len(list((self.root / "iterations").glob("*/next.json")))
        cur["t"] = round(time.time(), 3)
        write_atomic(self.root / PROGRESS, json.dumps(cur, indent=1))
        return cur

    def read_progress(self) -> dict:
        try:
            return read_json(self.root / PROGRESS, {})
        except json.JSONDecodeError:  # a write in flight
            return {}

    def status(self) -> dict:
        from dira.stop import history

        return {
            "name": self.meta["name"],
            "image": self.meta["image"],
            "iteration": self.iteration,
            "classes": self.meta["classes"],
            "n_units": self.meta["n_units"],
            "n_blocks": self.meta["n_blocks"],
            "active_blocks": self.meta["active_blocks"],
            "n_labels": int(len(self.active_labels())),
            "usd": round(self.spent_usd(), 2),
            "constants": self.k,
            "n_holdout_blocks": len(self.holdout),
            "ablation": self.ablation,
            "out_dir": self.meta["out_dir"],
            "history": history(self),
        }

    def ledger_entries(self) -> list[dict]:
        return runner.read_jsonl(self.root / "ledger.jsonl")

    def accounted_jobs(self) -> set[str]:
        """The label jobs the ledger has ingested: their labels and cost are on disk."""
        return {j for e in self.ledger_entries() for j in e.get("jobs", ())}

    def spent_usd(self) -> float:
        return sum(e.get("usd") or 0.0 for e in self.ledger_entries())

    def remaining_usd(self) -> float | None:
        usd_max = self.k.get("usd_max")
        return None if usd_max is None else max(0.0, float(usd_max) - self.spent_usd())

    def _acp(self) -> bool:
        """Whether jobs run as sessions of one Copilot `--acp` process, not a process each."""
        from dira.agents import runners

        k = self.k
        return k["transport"] == "acp" and runners.get(k["runner"]).acp

    def pool(self):
        """The run's Copilot session pool (`dira.agents.acp`) when `_acp`, else None."""
        if not self._acp():
            return None
        from dira.agents import acp, runners

        return acp.pool_for(self, runners.get(self.k["runner"]))

    def mapped(self) -> list[tuple[int, Path]]:
        """The iterations whose map is on disk."""
        from dira.domain import MAP

        return [(t, d) for t, d in self.iterations() if (d / MAP).exists()]

    def tidy(self) -> None:
        """Delete the maps of all but the latest `keep_maps` iterations (0: keep every one)."""
        from dira import domain

        if self.k["keep_maps"]:
            for _, d in self.mapped()[: -self.k["keep_maps"]]:
                domain.drop(d)

    def recycle(self) -> None:
        """Drop this iteration's Copilot process; the next one starts fresh (`acp.Pool.recycle`)."""
        if not self._acp():
            return
        from dira.agents import acp

        pool = acp.pool_of(self)
        if pool is not None:
            pool.recycle()

    def warm(self) -> None:
        """Start what the first iteration's jobs would otherwise wait for: the pool's process and
        first sessions, or the HTTP unit server the CLI jobs share, off the iteration's critical
        path."""
        from dira.agents import runners, unit_http

        if not self.labeler_tools():
            return  # fixed-image labelers: no unit server, no sessions to keep warm
        pool = self.pool()
        if pool is not None:
            pool.warm()
        elif runners.get(self.k["runner"]).http_unit:
            unit_http.server_for(self)

    def run(self, job: runner.Job, model: str | None = None) -> runner.Result:
        from contextlib import nullcontext

        from dira.agents import runners, unit_http

        k = self.k
        pool = self.pool()
        bound = nullcontext()  # a CLI job on the shared HTTP server binds its token for its life
        if pool is None and job.mcp is not None and job.mcp.url is not None:
            srv = unit_http.server_for(self)  # restarted since the job was built: its new port
            job.mcp = replace(job.mcp, url=srv.url)
            token = dict(job.mcp.headers)[unit_http.HEADER]
            bound = srv.bound(token, Path(job.run_dir).resolve())
        with bound:
            return runner.run_job(
                job,
                runners.get(k["runner"]),
                model=model or k["model"],
                effort=k["effort"],
                timeout_s=k["timeout_s"],
                attempt_fn=None if pool is None else pool.attempt,
            )

    def unit_mcp(self, run_dir: Path, unit: int | None = None) -> runner.McpSpec:
        args = ["-P", "-m", "dira.agents.unit_server", "--project", str(self.root.resolve())]
        args += ["--run-dir", str(run_dir.resolve())]
        if unit is not None:
            args += ["--unit", str(unit)]
        return runner.McpSpec(command=sys.executable, args=tuple(args))

    def unit_job_mcp(self, run_dir: Path) -> runner.McpSpec | None:
        """A labeler's unit server: None when the Copilot session pool attaches it, the run's
        shared HTTP server (named by a per-job header) when the runner reaches it, else a stdio
        server launched per job."""
        from dira.agents import runners, unit_http

        if self._acp():
            return None  # the pool binds the HTTP server per session
        if runners.get(self.k["runner"]).http_unit:
            import uuid

            srv = unit_http.server_for(self)
            headers = ((unit_http.HEADER, uuid.uuid4().hex),)
            return runner.McpSpec(url=srv.url, headers=headers)
        return self.unit_mcp(run_dir)

    def unit_job(
        self,
        prompt: str,
        run_dir: Path,
        schema: dict,
        role: str,
        image: Path | None = None,
    ) -> runner.Job:
        """One sub-agent job; the run dir's name is its id in the memory. Labelers get `read`
        (bound by their claim) and the memory tools the ablation keeps; the judge, and a
        fixed-image labeler (role `patch`), get their one image and no tools."""
        tools = self.labeler_tools() if role == "labeler" else ()
        mcp = self.unit_job_mcp(run_dir) if tools else None
        return runner.Job(prompt, run_dir, schema, mcp=mcp, tools=tools, image=image, web=self.web)

    def rng(self, salt: int = 0, t: int | None = None) -> np.random.Generator:
        it = self.iteration if t is None else int(t)
        return np.random.default_rng([int(self.k["seed"]), it, salt])
