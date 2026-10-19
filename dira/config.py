# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""dira/config.toml: the answers the assistant saves, in two layers (machine defaults under
~/.config/dira, the project's own dira/config.toml), and the loop constants derived from them."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

USER_PATH = (
    Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "dira" / "config.toml"
)
DEFAULTS: dict[str, dict[str, Any]] = {
    "project": {
        "labelers": 9,
        "max_iters": 5,
    },
    "runner": {"name": "", "labeler_model": "", "judge_model": "", "effort": "high"},
    "advanced": {},
    "ablation": {},
}
# `[project] seed_from` has no default: the run directory of a finished run of the same image and
# seed whose iteration-0 labels this run starts from instead of labeling its own first batch.
# `[project] continue_from` has no default: the run directory of an earlier run on the same grid
# and classes whose active labels, notes and latest judge findings this run starts from.
# [ablation]: switches for controlled experiments; the defaults are DIRA as shipped. `tools`
# false gives every labeler one fixed image of its site and no tools; `zoom`, `bands` and
# `timeseries` prune the `read` tool's options, and `at` false keeps every read at the site;
# `notes` and `history` prune the shared memory; `mistakes` false posts no mistake reviews;
# `holdout_tiles` (tile ids) are never sampled but still mapped; `patch_units` is the fixed image's
# half-width in units; `web` false keeps every agent (labelers and judge) off the web; `abstain`
# false takes "unknown" out of the labelers' answers: every site gets a class.
ABLATION: dict[str, Any] = {
    "tools": True,
    "zoom": True,
    "bands": True,
    "timeseries": True,
    "notes": True,
    "history": True,
    "mistakes": True,
    "holdout_tiles": [],
    "patch_units": 8,
    "web": True,
    "at": True,
    "abstain": True,
}
# [ablation] keys an old config.toml may hold and DIRA ignores: `hints` (Sep 2026: task lines
# never show the map's guess) and `practice` (Oct 2026, with the practice tools)
REMOVED_ABLATION = ("hints", "practice")
ASKED = ("imagery", "classes")  # the keys without a default: the agent asks for them
BRIEF = "BRIEF.md"
MAX_WORKERS = 48
EPOCH_ITERS = 3  # the judge reviews the map every this many iterations, at most max_iters


def epoch_for(max_iters: int) -> int:
    return min(int(max_iters), EPOCH_ITERS)


@dataclass
class Config:
    project_dir: Path  # the dira/ folder inside the user's project
    data: dict[str, dict[str, Any]]
    layers: dict[str, dict] = field(default_factory=dict)  # "user" and "project" as read

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.data.get(section, {})

    @property
    def project(self) -> dict[str, Any]:
        return self.data["project"]

    def path(self, p) -> Path:
        """`p` as an absolute path; a relative one is relative to the user's project."""
        path = Path(str(p)).expanduser()
        return path if path.is_absolute() else (self.project_dir.parent / path).resolve()

    @property
    def imagery(self) -> list[Path]:
        """The imagery files, folders or patterns."""
        return [self.path(p) for p in self.project.get("imagery") or []]

    @property
    def image(self) -> Path:
        if not self.imagery:
            raise KeyError("no imagery saved: run setup first")
        return self.imagery[0]

    @property
    def name(self) -> str:
        n = str(self.project.get("name") or self.image.stem)
        if n in (".", "..") or "/" in n or "\\" in n:
            raise ValueError(f"name {n!r} must be a plain folder name: it becomes dira/runs/{n}")
        return n

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.project["classes"]]

    @property
    def run_root(self) -> Path:
        return self.project_dir / "runs" / self.name

    @property
    def out_dir(self) -> Path:
        return self.project_dir / "out" / self.name

    @property
    def cache_dir(self) -> Path:
        return self.project_dir / "cache"

    @property
    def pipeline_path(self) -> Path:
        return self.project_dir / "pipeline.py"


def upgraded(data: dict) -> dict:
    """Saved settings under today's keys: cells and blocks as tiles, and the one `[project]
    image` of before Oct 2026 as `imagery`."""
    data = renamed(data)
    p = data.get("project", {})
    if "image" in p and "imagery" not in p:
        data["project"] = {k: v for k, v in p.items() if k != "image"} | {"imagery": [p["image"]]}
    return data


def _read(path: Path) -> dict:
    return upgraded(tomllib.loads(path.read_text())) if path.exists() else {}


def merge(base: dict, over: dict) -> dict:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


# DIRA called tiles cells, then blocks, before Oct 2026: saved runs and configs read under the
# new keys. Keys of retired settings (seed_blocks, new_blocks_per_iter, active_blocks) stay
# as they are and nothing reads them.
OLD_KEYS = {
    "cell": "tile",
    "cells": "tiles",
    "cell_m": "tile_m",
    "cell_units": "tile_units",
    "cell_source": "tile_source",
    "n_cells": "n_tiles",
    "holdout_cells": "holdout_tiles",
    "n_holdout_cells": "n_holdout_tiles",
    "block": "tile",
    "blocks": "tiles",
    "block_m": "tile_m",
    "block_units": "tile_units",
    "block_source": "tile_source",
    "n_blocks": "n_tiles",
    "holdout_blocks": "holdout_tiles",
    "n_holdout_blocks": "n_holdout_tiles",
}


def renamed(obj: Any, keys: dict[str, str] = OLD_KEYS) -> Any:
    """`obj` with every key of `keys` under its new name, at any depth."""
    if isinstance(obj, dict):
        return {keys.get(k, k): renamed(v, keys) for k, v in obj.items()}
    if isinstance(obj, list):
        return [renamed(v, keys) for v in obj]
    return obj


def load(project_dir: Path) -> Config:
    project_dir = Path(project_dir)
    user, project = _read(USER_PATH), _read(project_dir / "config.toml")
    return Config(
        project_dir, merge(merge(DEFAULTS, user), project), {"user": user, "project": project}
    )


def missing(cfg: Config) -> list[str]:
    have = cfg.layers.get("project", {}).get("project", {})
    return [k for k in ASKED if have.get(k) in (None, "", [])]


def toml_value(v: Any) -> str:
    """A TOML literal for a scalar, a flat list, or a flat table (also the values Codex's
    `-c key=value` takes)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return (
            "{" + ", ".join(f"{json.dumps(str(k))} = {toml_value(x)}" for k, x in v.items()) + "}"
        )
    return json.dumps(str(v), ensure_ascii=False)  # TOML is UTF-8: no surrogate pairs


def dumps(data: dict) -> str:
    lines: list[str] = []

    def table(name: str, d: dict) -> None:
        scalars = {k: v for k, v in d.items() if not isinstance(v, dict)}
        subs = {k: v for k, v in d.items() if isinstance(v, dict)}
        if scalars or not subs:
            lines.append(f"[{name}]")
            lines.extend(f"{k} = {toml_value(v)}" for k, v in scalars.items())
            lines.append("")
        for k, v in subs.items():
            table(f"{name}.{k}", v)

    for name, d in data.items():
        table(name, d)
    return "\n".join(lines).rstrip() + "\n"


def save(config_dir: Path, **sections: dict) -> Path:
    """Merge `sections` into `config_dir`/config.toml (created when missing): the project's
    dira/ folder, or `USER_PATH.parent` for the machine-wide defaults."""
    path = Path(config_dir) / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = merge(
        _read(path), {k: {a: b for a, b in v.items() if b is not None} for k, v in sections.items()}
    )
    path.write_text(dumps(data))
    return path


TRIAL = {"max_iters": 2, "labelers": 2}  # the default trial: every part runs once


def trial(
    cfg: Config,
    iters: int | None = None,
    labelers: int | None = None,
    labeler_model: str | None = None,
    judge_model: str | None = None,
    effort: str | None = None,
) -> Config:
    """`cfg` as a small run of its own, `<name>-trial`: the same pipeline.py, the judge every
    iteration. The samplers act only between iterations, so a trial has 2 or more."""
    n = TRIAL["max_iters"] if iters is None else int(iters)
    if n < 2:
        raise ValueError("a trial needs 2 iterations or more: the samplers skip the last")
    project = {
        "name": f"{cfg.name}-trial",
        "trial": True,
        "max_iters": n,
        "labelers": int(labelers or TRIAL["labelers"]),
        "iters_per_epoch": 1,
    }
    run = {"labeler_model": labeler_model, "judge_model": judge_model, "effort": effort}
    run = {k: v for k, v in run.items() if v}
    return Config(cfg.project_dir, merge(cfg.data, {"project": project, "runner": run}), cfg.layers)


def ablation_for(cfg: Config) -> dict[str, Any]:
    """The `[ablation]` section over its defaults, checked: known keys, tile ids, a
    fixed-image half-width within the `read` tool's largest buffer."""
    from dira.read import BUFFER_UNITS

    given = dict(cfg["ablation"])
    for key in REMOVED_ABLATION:
        given.pop(key, None)
    unknown = sorted(set(given) - set(ABLATION))
    if unknown:
        raise ValueError(f"unknown [ablation] keys: {', '.join(unknown)}")
    out = ABLATION | given
    for key, default in ABLATION.items():
        if isinstance(default, bool):
            out[key] = bool(out[key])
    out["holdout_tiles"] = sorted(
        {t if isinstance(t, int) else str(t) for t in out["holdout_tiles"]}, key=str
    )
    out["patch_units"] = int(out["patch_units"])
    if not 1 <= out["patch_units"] <= BUFFER_UNITS:
        raise ValueError(f"patch_units must be between 1 and {BUFFER_UNITS}")
    return out


def constants_for(cfg: Config, unit_m: float | None = None) -> dict[str, Any]:
    """The loop constants from the few saved knobs; `[advanced]` overrides any of them.
    `unit_m` is the dataset's resolved unit; without it the saved one, if any."""
    from dira.agents import runners
    from dira.agents.runners.base import EFFORTS

    p, r = cfg.project, cfg["runner"]
    labelers, iters = int(p["labelers"]), int(p["max_iters"])
    if labelers < 1 or iters < 1:
        raise ValueError(f"labelers and max_iters must be 1 or more: {labelers}, {iters}")
    for key in ("unit_m", "tile_m"):
        if p.get(key) is not None and float(p[key]) <= 0:
            raise ValueError(f"{key} must be more than 0: {p[key]}")
    names = [str(c).strip().lower() for c in p.get("classes") or []]
    if names and (len(names) < 2 or "" in names or len(set(names)) < len(names)):
        raise ValueError(f"give two or more classes whose names differ, case aside: {names}")
    unit = p.get("unit_m") if unit_m is None else unit_m
    # the judge runs once per epoch; 0 turns it off
    epoch = epoch_for(iters) if p.get("iters_per_epoch") is None else int(p["iters_per_epoch"])
    name = str(r.get("name") or runners.default_name())
    default_model = runners.get(name).default_model
    model = r.get("labeler_model") or default_model
    k: dict[str, Any] = {
        "batch_size": labelers,
        "workers": min(labelers, MAX_WORKERS),
        "similarity_uncertainty_split": 0.5,
        "min_sep_m": None if unit is None else 14 * float(unit),
        "n_panels": 4,
        "eps": 0.01,
        "delta": 0.1,
        "max_iters": iters,
        "iters_per_epoch": epoch,
        "n_max": labelers * iters,
        "usd_max": p.get("budget_usd"),
        "runner": name,
        "model": model,
        "judge_model": r.get("judge_model") or model,
        "effort": str(r.get("effort") or "high"),
        "timeout_s": 600,
        "seed": 0,
        "confidence_factor": {"high": 1.0, "medium": 0.6, "low": 0.3},
        "transport": "acp",  # Copilot: sessions of one process; "cli": a process per job
        "early_stop": True,  # False: only the caps stop a run, never the plateau rule
        "ablation": ablation_for(cfg),
        # a tiled grid maps at most this many tiles with data a round, 0 every one; the tiles
        # holding labels always
        "max_tiles": int(p.get("max_tiles") or 0),
        # disk caps, 0 for none: a tiled run's feature cache in GB (the tiles read longest ago
        # go), and the iterations whose maps are kept (the latest ones)
        "cache_gb": float(p.get("cache_gb") or 0),
        "keep_maps": int(p.get("keep_maps") or 0),
    }
    if k["effort"] not in EFFORTS:
        raise ValueError(f"effort must be one of {', '.join(EFFORTS)}: {k['effort']}")
    if k["max_tiles"] < 0:
        raise ValueError(f"[project] max_tiles must be 0 (every tile) or more: {k['max_tiles']}")
    for key in ("cache_gb", "keep_maps"):
        if k[key] < 0:
            raise ValueError(f"[project] {key} must be 0 (no cap) or more: {k[key]}")
    unknown = sorted(set(cfg["advanced"]) - set(k))
    if unknown:
        raise ValueError(f"unknown [advanced] keys: {', '.join(unknown)}")
    return k | dict(cfg["advanced"])
