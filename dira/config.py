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
    "runner": {"name": "", "labeler_model": "", "effort": "high"},
    "advanced": {},
}
# `[project] continue_from` has no default: the run directory of an earlier run on the same grid
# and classes whose active labels and notes this run starts from.
ASKED = ("imagery", "classes")  # the keys without a default: the agent asks for them
BRIEF = "BRIEF.md"
MAX_WORKERS = 48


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


def _read(path: Path) -> dict:
    return tomllib.loads(path.read_text()) if path.exists() else {}


def merge(base: dict, over: dict) -> dict:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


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
SIZE_KEYS = ("batch_size", "workers", "n_max", "max_iters")  # a trial's own, from its knobs


def trial(
    cfg: Config,
    iters: int | None = None,
    labelers: int | None = None,
    labeler_model: str | None = None,
    effort: str | None = None,
) -> Config:
    """`cfg` as a small run of its own, `<name>-trial`: the same pipeline.py, sized only by its
    own `iters` and `labelers`, so the big run's `[advanced]` sizes stay out. The samplers'
    `pick` acts only between iterations, so a trial has 2 or more."""
    n = TRIAL["max_iters"] if iters is None else int(iters)
    if n < 2:
        raise ValueError("a trial needs 2 iterations or more: the samplers skip the last")
    project = {
        "name": f"{cfg.name}-trial",
        "trial": True,
        "max_iters": n,
        "labelers": int(labelers or TRIAL["labelers"]),
    }
    run = {"labeler_model": labeler_model, "effort": effort}
    run = {k: v for k, v in run.items() if v}
    data = merge(cfg.data, {"project": project, "runner": run})
    data["advanced"] = {k: v for k, v in data.get("advanced", {}).items() if k not in SIZE_KEYS}
    return Config(cfg.project_dir, data, cfg.layers)


def constants_for(cfg: Config, unit_m: float | None = None) -> dict[str, Any]:
    """The loop constants from the few saved knobs; `[advanced]` overrides any of them.
    `unit_m` is the dataset's resolved unit; without it the saved one, if any."""
    from dira.agents import runners
    from dira.agents.prompts import ROLES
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
    name = str(r.get("name") or runners.default_name())
    default_model = runners.get(name).default_model
    model = r.get("labeler_model") or default_model
    k: dict[str, Any] = {
        "batch_size": labelers,
        "workers": min(labelers, MAX_WORKERS),
        "min_sep_m": None if unit is None else 14 * float(unit),
        "eps": 0.01,  # the stop rule: under this share of the map changed, WINDOW times running
        "max_iters": iters,
        "n_max": labelers * iters,
        "runner": name,
        "model": model,
        "effort": str(r.get("effort") or "high"),
        **{
            f"{role}_capabilities": cfg[role].get("capabilities", list(caps))
            for role, caps in ROLES.items()
        },
        "timeout_s": 600,
        "seed": 0,
        "confidence_factor": {"high": 1.0, "medium": 0.6, "low": 0.3},
        "early_stop": True,  # False: only the caps stop a run, never the plateau rule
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
    k |= dict(cfg["advanced"])
    for role, known in ROLES.items():  # checked after any [advanced] override
        caps = k[f"{role}_capabilities"]
        if not isinstance(caps, list) or not all(isinstance(c, str) and c in known for c in caps):
            raise ValueError(f"[{role}] capabilities must list some of {', '.join(known)}: {caps}")
        k[f"{role}_capabilities"] = [c for c in known if c in caps]
    return k
