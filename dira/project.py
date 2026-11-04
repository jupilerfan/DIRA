# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""On-disk run state: dira/runs/<name>/ with labels, cached features, iterations, ledger."""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dira import config, memory, pipelinefile, read
from dira.agents import runner
from dira.agents.prompts import CAPABILITIES, ROLES
from dira.core import Pipeline, part_path, read_json, write_atomic

if TYPE_CHECKING:
    import pandas as pd

    from dira.memory import Memory

# every tool a labeler's tool server can serve (`agents.unit_server`); `Project.labeler_tools`
# keeps those of the run's capabilities
LABELER_TOOLS = (*read.TOOL_NAMES, *memory.TOOLS)
LABEL_COLUMNS = ["unit", "label", "confidence", "reason", "iteration", "dropped", "job", "answer"]
LABEL_DTYPES = ["int64", "int64", "object", "object", "int64", "bool", "object", "object"]
PROGRESS = "progress.json"
_PIPELINES: dict[tuple, Pipeline] = {}
_ASKS_LOCK = threading.Lock()
# drop the cached cases before interpreter teardown: a dataset's GDAL objects must not outlive
# rasterio's own cleanup (they raise in their finalizers otherwise)
atexit.register(_PIPELINES.clear)


# project keys a resume may change (loop bounds and text), plus `continue_from`, consumed at create
RESUMABLE = (
    "labelers",
    "max_iters",
    "brief",
    "name",
    "continue_from",
    "cache_gb",
    "keep_maps",
)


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
        spec = pipeline.dataset.grid_spec() if saved else {}
        if saved and spec != {k: saved.get(k) for k in spec}:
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
        self.meta = json.loads((self.root / "project.json").read_text())
        self._features: Any = None
        self._asks: dict[int, int] = {}  # the asks made so far in each iteration

    @classmethod
    def create(cls, root: Path, cfg: config.Config) -> Project:
        root = Path(root)
        if (root / "project.json").exists():
            raise FileExistsError(f"project exists: {root}")
        c = pipelinefile.load_pipeline(cfg)
        k = config.constants_for(cfg, c.unit_m)
        root.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": cfg.name,
            "project_dir": str(cfg.project_dir.resolve()),
            "image": str(cfg.image),
            "out_dir": str(cfg.out_dir.resolve()),
            "constants": k,
            "iteration": 0,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_units": c.n_units,
            "n_tiles": c.dataset.n_tiles,
            "side": int(c.dataset.side),
            "unit_m": float(c.unit_m),
            "classes": c.classes,
        }
        if c.dataset.tiled:
            spec = c.dataset.grid_spec()
            meta |= {"tiled": True, "grid": spec}
            if spec and not cfg.project.get("grid"):  # pinned: unit ids never move between runs
                cfg.project["grid"] = spec
                config.save(cfg.project_dir, project={"grid": spec})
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
        """The config this run was created with."""
        return config.Config(self.project_dir, self.meta["config"])

    def drift(self, cfg: config.Config) -> list[str]:
        """What the live `cfg` and pipeline.py change about this run's pipeline: every project
        setting but the loop constants, and the pipeline file itself."""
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
        return load_pipeline(self)

    @property
    def k(self) -> dict:
        return self.meta["constants"]

    def capabilities(self, role: str) -> tuple[str, ...]:
        # a run from before has them all
        return tuple(self.k.get(f"{role}_capabilities", ROLES[role]))

    @property
    def labeler_tools(self) -> tuple[str, ...]:
        on = self.capabilities("labeler")
        off = {t for n, c in CAPABILITIES.items() if n not in on for t in c.tools}
        return tuple(t for t in LABELER_TOOLS if t not in off)

    @property
    def train_tiles(self) -> list[str]:
        """The tiles a sampler draws from: every tile of one image, or on a tiled grid this
        iteration's domain."""
        return self.domain_tiles() if self.tiled else self.pipeline.dataset.tile_ids()

    @property
    def tiled(self) -> bool:
        """A run on a tiled grid: it maps and samples its domain only."""
        return bool(self.meta.get("tiled"))

    def domain_tiles(self) -> list[str]:
        """The tiles a tiled run maps this iteration, at most `max_tiles` of the arrived ones (0:
        all): until the cap the last iteration's tiles and new ones, then `tilerank` swaps the
        least diverse of the last map for new ones. New tiles are those never mapped, in a fixed
        shuffled order. The seed iteration keeps to whole tiles (the area clips none of them)
        while any has arrived."""
        import hashlib

        from dira import domain, tilerank

        ds = self.pipeline.dataset
        arrived = (self.iteration == 0 and ds.full_tiles()) or ds.tile_ids()
        cap = int(self.k["max_tiles"])
        if not cap:
            return arrived
        last: list[str] = []
        seen: set[str] = set()
        src = None  # the last iteration that mapped tiles: its tiles and their class counts
        for t in range(self.iteration):
            got = domain.tiles(self.it_dir(t))
            if got is not None:
                last, src = got, t
                seen.update(got)
        seed = self.k["seed"]
        new = sorted(
            (t for t in arrived if t not in seen),
            key=lambda t: hashlib.sha1(f"{seed}:{t}".encode(), usedforsecurity=False).digest(),
        )
        ok = set(arrived)
        counts = domain.tile_classes(self.it_dir(src)) if src is not None else {}
        H = tilerank.entropy(counts, len(self.pipeline.classes))
        return tilerank.next_tiles([t for t in last if t in ok], H, new, cap)

    def domain_units(self, tiles: list[str] | None = None) -> np.ndarray:
        """A tiled run's units: every valid unit of `tiles` (this iteration's domain tiles by
        default), whole."""
        ds = self.pipeline.dataset
        return ds.units_of_tiles(self.domain_tiles() if tiles is None else tiles)

    def candidates(self) -> np.ndarray:
        """Units a sampler may pick from: the valid units; on a tiled grid those of this
        iteration's domain, or of every arrived tile in a run without a map, which encodes
        nothing and so needs no domain."""
        if not self.tiled:
            return self.pipeline.dataset.valid_units
        if not self.pipeline.makes_map:
            ds = self.pipeline.dataset
            return ds.units_of_tiles(ds.tile_ids())
        from dira.domain import DOMAIN

        path = self.it_dir() / DOMAIN
        return np.load(path) if path.exists() else self.domain_units()

    def memory(self) -> Memory:
        return memory.Memory(self.root)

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
        encoder = self.pipeline.encoder
        if encoder is None:
            raise ValueError("the pipeline has no encoder: its run only labels")
        if self.tiled:
            from dira.tilestore import FeatureStore

            ds = self.pipeline.dataset
            root = self.snapshot.cache_dir / "tiles"
            cap = int(self.k["cache_gb"] * 1e9)
            store = FeatureStore(ds, encoder, root, max_bytes=cap)
            self._features = store
            return store
        path = self.root / "features.npy"
        if path.exists():
            self._features = np.load(path, mmap_mode="r")
            return self._features
        X = encoder.encode_all()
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
        """Held around the loop's read-modify-write of labels.parquet; a client that edits the
        labels while a run labels takes it too, so neither write is lost."""
        with (self.root / "labels.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def active_labels(self) -> pd.DataFrame:
        """Each labeled unit's newest class: the rows the model trains on."""
        df = self.labels()
        df = df[(~df["dropped"]) & (df["label"] >= 0)].sort_values("iteration", kind="stable")
        return df.drop_duplicates("unit", keep="last")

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
        iterations (those that sampled, or whose stop check stopped the run) every time."""
        cur = self.read_progress()
        cur |= fields
        cur["iterations_done"] = len(self.finished())
        cur["t"] = round(time.time(), 3)
        write_atomic(self.root / PROGRESS, json.dumps(cur, indent=1))
        return cur

    def finished(self) -> set[int]:
        """The iterations that sampled, or whose stop check stopped the run."""
        return {
            t
            for t, d in self.iterations()
            if (d / "next.json").exists() or read_json(d / "stop.json", {}).get("stop")
        }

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
            "n_tiles": self.meta.get("n_tiles"),
            "n_labels": int(len(self.active_labels())),
            "usd": round(self.spent_usd(), 2),
            "tokens": self.tokens(),
            "constants": self.k,
            "out_dir": self.meta["out_dir"],
            "history": history(self),
        }

    def ledger_entries(self) -> list[dict]:
        return runner.read_jsonl(self.root / "ledger.jsonl")

    def accounted_jobs(self) -> set[str]:
        """The label jobs the ledger has ingested: their labels and cost are on disk."""
        return {j for e in self.ledger_entries() for j in e.get("jobs", ())}

    def spent_usd(self) -> float:
        """What the CLIs reported in dollars; a CLI that reports no cost adds nothing."""
        return sum(e.get("usd") or 0.0 for e in self.ledger_entries())

    def tokens(self, iteration: int | None = None) -> dict[str, int]:
        """The agent jobs' tokens by kind, of every iteration or of one."""
        entries = self.ledger_entries()
        mine = [e for e in entries if iteration is None or e.get("iteration") == iteration]
        return runner.sum_tokens(e.get("tokens") for e in mine)

    def ledger_jobs(self, stage: str, results: dict[str, runner.Result]) -> None:
        """One ledger line for `results` (job id to result): their cost and tokens."""
        usd = sum(r.cost_usd or 0.0 for r in results.values())
        tokens = runner.sum_tokens(r.tokens for r in results.values())
        entry = {"stage": stage, "n": len(results), "usd": round(usd, 4), "tokens": tokens}
        self.ledger(entry | {"jobs": sorted(results)})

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

    def warm(self) -> None:
        """Start the HTTP tool server the jobs share, off the first iteration's critical path."""
        from dira.agents import unit_http

        unit_http.server_for(self)

    def run(self, job: runner.Job, model: str | None = None) -> runner.Result:
        from contextlib import nullcontext

        from dira.agents import runners, unit_http

        k = self.k
        bound = nullcontext()  # a job on the shared HTTP server binds its token for its life
        if job.mcp is not None:
            srv = unit_http.server_for(self)  # restarted since the job was built: its new port
            job.mcp = replace(job.mcp, url=srv.url)
            token = dict(job.mcp.headers)[unit_http.HEADER]
            bound = srv.bound(token, Path(job.run_dir).resolve())
        with bound as available_tools:
            if available_tools is not None:
                job.tools = tuple(name for name in job.tools if name in available_tools)
            return runner.run_job(
                job,
                runners.get(k["runner"]),
                model=model or k["model"],
                effort=k["effort"],
                timeout_s=k["timeout_s"],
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
        """One sub-agent job; the run dir's name is its id in the memory. A labeler gets
        `tools` on the run's HTTP tool server, named by a per-job header (its `read` bound to
        its task's site); a job without tools can get one `image`."""
        mcp = None
        if tools:
            import uuid

            from dira.agents import unit_http

            headers = ((unit_http.HEADER, uuid.uuid4().hex),)
            mcp = runner.McpSpec(url=unit_http.server_for(self).url, headers=headers)
        return runner.Job(prompt, run_dir, schema, mcp=mcp, tools=tools, image=image, web=web)

    def ask(self, prompt: str, schema: dict, image: Path | None = None) -> dict | None:
        """One agent job without tools on the run's CLI, for a sampler (`SampleContext.ask`):
        the answer shaped by `schema`, or None when the job failed. Its cost and tokens go to
        the ledger."""
        t = self.iteration
        with _ASKS_LOCK:  # the n-th ask of an iteration keeps its name: a resume reuses it
            n = self._asks[t] = self._asks.get(t, -1) + 1
        run_dir = self.it_dir() / "runs" / "ask" / f"a{t}_{n:02d}"
        web = "web" in self.capabilities("sampler")
        res = self.run(self.unit_job(prompt, run_dir, schema, image=image, web=web))
        if run_dir.name not in self.accounted_jobs():
            self.ledger_jobs("ask", {run_dir.name: res})
        return res.data if res.ok else None

    def rng(self, salt: int = 0, t: int | None = None) -> np.random.Generator:
        it = self.iteration if t is None else int(t)
        return np.random.default_rng([int(self.k["seed"]), it, salt])
