# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dira.layout import Box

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
ASKED = ("imagery", "classes", "region")
BRIEF = "BRIEF.md"
MAX_WORKERS = 48


def workers(settings: dict) -> int:
    return min(int(settings["batch_size"]), MAX_WORKERS)


@dataclass
class Config:
    project_dir: Path
    data: dict[str, dict[str, Any]]

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.data.get(section, {})

    @property
    def project(self) -> dict[str, Any]:
        return self.data["project"]

    def path(self, p) -> Path:
        path = Path(str(p)).expanduser()
        return path if path.is_absolute() else (self.project_dir.parent / path).resolve()

    @property
    def imagery(self) -> list[Path]:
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
    def region(self) -> Box:
        from dira.layout import Box

        return Box.from_dict(self.project.get("region"))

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
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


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
    return Config(project_dir, merge(merge(DEFAULTS, user), project))


def missing(cfg: Config) -> list[str]:
    return [k for k in ASKED if cfg.project.get(k) in (None, "", [])]


def home() -> Path:
    return Path(os.environ.get("DIRA_HOME") or Path.cwd() / "dira").resolve()


def setup(
    h: Path,
    imagery: list[str] | None = None,
    classes: list[str] | None = None,
    name: str | None = None,
    unit_m: float | None = None,
    region: dict | None = None,
    brief_text: str | None = None,
    labelers: int | None = None,
    runner: str | None = None,
    labeler_model: str | None = None,
    effort: str | None = None,
    max_iters: int | None = None,
    labeler_capabilities: list[str] | None = None,
    sampler_capabilities: list[str] | None = None,
    description: str | None = None,
    colors: list[str] | None = None,
) -> dict:
    from dira import facts, runctl
    from dira.layout import Box
    from dira.run import is_run

    if region is not None:
        try:
            region = Box.from_dict(region).as_dict()
        except ValueError as exc:
            raise ValueError(f"nothing saved: {exc}") from exc
    project = {
        "imagery": imagery,
        "classes": [c.strip() for c in classes] if classes else None,
        "name": name,
        "unit_m": unit_m,
        "region": region,
        "labelers": labelers,
        "max_iters": max_iters,
        "description": description,
        "colors": colors,
    }
    run = {"name": runner, "labeler_model": labeler_model, "effort": effort}
    given = {
        s: {k: v for k, v in d.items() if v is not None}
        for s, d in (("project", project), ("runner", run))
    }
    for role, caps in (("labeler", labeler_capabilities), ("sampler", sampler_capabilities)):
        if caps is not None:
            given[role] = {"capabilities": caps}
    cfg = Config(h, merge(load(h).data, given))
    if not cfg.imagery or not cfg.project.get("classes") or not cfg.project.get("region"):
        raise ValueError("give imagery, classes and region on the first setup")
    try:
        settings_for(cfg)
    except ValueError as exc:
        raise ValueError(f"nothing saved: {exc}") from exc
    if runctl.locked(cfg.run_root):
        raise ValueError(f"run '{cfg.name}' is live: stop() before changing its setup")
    save(h, **given)
    if brief_text:
        (h / BRIEF).write_text(brief_text.strip() + "\n", encoding="utf-8")
    warnings = [f"{p} matches no file" for p in cfg.imagery if next(facts.files(p), None) is None]
    if is_run(cfg.run_root):
        warnings.append(
            f"run '{cfg.name}' exists and keeps the config it was created with; run() "
            "resumes it, setup(name=...) starts a new run"
        )
    if not cfg.pipeline_path.exists():
        todo = "write dira/pipeline.py (see dira://contracts), then check()"
    else:
        todo = "check()"
    return {"warnings": warnings, "next": todo}


def toml_value(v: Any) -> str:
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
    return json.dumps(str(v), ensure_ascii=False)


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
    path = Path(config_dir) / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = merge(
        _read(path), {k: {a: b for a, b in v.items() if b is not None} for k, v in sections.items()}
    )
    path.write_text(dumps(data), encoding="utf-8")
    return path


TRIAL = {"max_iters": 2, "labelers": 2}
SIZE_KEYS = ("batch_size", "max_iters")


def trial(
    cfg: Config,
    iters: int | None = None,
    labelers: int | None = None,
    labeler_model: str | None = None,
    effort: str | None = None,
) -> Config:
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
    return Config(cfg.project_dir, data)


def settings_for(cfg: Config) -> dict[str, Any]:
    from dira.agents import runners
    from dira.agents.prompts import ROLES
    from dira.agents.runners import EFFORTS

    p, r = cfg.project, cfg["runner"]
    labelers, iters = int(p["labelers"]), int(p["max_iters"])
    if labelers < 1 or iters < 1:
        raise ValueError(f"labelers and max_iters must be 1 or more: {labelers}, {iters}")
    if p.get("unit_m") is not None and float(p["unit_m"]) <= 0:
        raise ValueError(f"unit_m must be more than 0: {p['unit_m']}")
    if p.get("region") is not None:
        cfg.region.require_meters()
    names = [str(c).strip().lower() for c in p.get("classes") or []]
    if names and ("" in names or len(set(names)) < len(names)):
        raise ValueError(f"give classes whose names differ, case aside: {names}")
    name = str(r.get("name") or runners.default_name())
    default_model = runners.get(name).default_model
    model = r.get("labeler_model") or default_model
    settings: dict[str, Any] = {
        "batch_size": labelers,
        "eps": 0.01,
        "max_iters": iters,
        "runner": name,
        "model": model,
        "effort": str(r.get("effort") or "high"),
        **{
            f"{role}_capabilities": cfg[role].get("capabilities", list(caps))
            for role, caps in ROLES.items()
        },
        "image_budget": cfg["labeler"].get("image_budget"),
        "timeout_s": 600,
        "seed": 0,
        "early_stop": True,
    }
    if settings["effort"] not in EFFORTS:
        raise ValueError(f"effort must be one of {', '.join(EFFORTS)}: {settings['effort']}")
    unknown = sorted(set(cfg["advanced"]) - set(settings))
    if unknown:
        gone = " (n_max was removed)" if "n_max" in unknown else ""
        raise ValueError(f"unknown [advanced] keys: {', '.join(unknown)}{gone}")
    settings |= dict(cfg["advanced"])
    budget = settings["image_budget"]
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError(f"[labeler] image_budget must be a nonnegative integer: {budget}")
    for role, known in ROLES.items():
        caps = settings[f"{role}_capabilities"]
        if not isinstance(caps, list) or not all(isinstance(c, str) and c in known for c in caps):
            gone = " (memory and notes were removed)" if {"memory", "notes"} & set(caps) else ""
            raise ValueError(
                f"[{role}] capabilities must list some of {', '.join(known)}: {caps}{gone}"
            )
        settings[f"{role}_capabilities"] = [c for c in known if c in caps]
    return settings
