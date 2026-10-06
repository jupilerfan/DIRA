# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Band arithmetic for agents: evaluate a whitelisted expression over named band arrays,
collapse a series with a statistic, parse 1-indexed time selections, and lay out the text table
the `read` tool returns. No predefined indices live here; the agent writes the formula it wants."""

from __future__ import annotations

import ast
import operator
import warnings
from collections.abc import Callable, Mapping, Sequence

import numpy as np

STATS = ("mean", "median", "min", "max", "range", "std", "peak", "trough")
EPS = 1e-6


def _div(a, b):
    b = np.asarray(b, dtype=np.float64)
    small = np.abs(b) < EPS
    return np.where(small, np.nan, np.asarray(a, dtype=np.float64) / np.where(small, 1.0, b))


_BINOPS: dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _div,
    ast.Pow: operator.pow,
}
_FUNCS: dict[str, Callable] = {"abs": np.abs, "sqrt": np.sqrt, "log": np.log, "exp": np.exp}


def _eval(node: ast.AST, bands: dict[str, np.ndarray]):
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in bands:
            raise ValueError(f"unknown name {node.id!r}; bands are {', '.join(bands)}")
        return np.asarray(bands[node.id], dtype=np.float64)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        v = _eval(node.operand, bands)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval(node.left, bands), _eval(node.right, bands))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id not in _FUNCS or len(node.args) != 1:
            allowed = ", ".join(_FUNCS)
            raise ValueError(f"unknown function {node.func.id!r}; only {allowed} of one argument")
        return _FUNCS[node.func.id](_eval(node.args[0], bands))
    raise ValueError(f"unsupported syntax {type(node).__name__}; use + - * / ** ( ) and bands")


def names(expr: str) -> set[str]:
    """The band names `expr` uses (function names aside); none when it does not parse."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return set()
    funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in funcs}


def evaluate(expr: str, bands: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate `expr` over band arrays of one shape. Division by ~0 gives NaN."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"cannot parse {expr!r}: {exc.msg}") from exc
    with np.errstate(all="ignore"):
        out = _eval(tree.body, bands)
    shape = next(iter(bands.values())).shape
    return np.broadcast_to(np.asarray(out, dtype=np.float64), shape).astype(np.float32)


def collapse(x: np.ndarray, stat: str) -> float:
    """Collapse a 1-D series. `peak`/`trough` return the 1-indexed position of the max/min."""
    if stat not in STATS:
        raise ValueError(f"stat must be one of {', '.join(STATS)}; got {stat!r}")
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        return float("nan")
    if stat == "peak":
        return float(np.argmax(np.where(finite, x, -np.inf)) + 1)
    if stat == "trough":
        return float(np.argmin(np.where(finite, x, np.inf)) + 1)
    if stat == "range":
        return float(np.nanmax(x) - np.nanmin(x))
    fn = {"mean": np.nanmean, "median": np.nanmedian, "min": np.nanmin, "max": np.nanmax}
    return float(fn.get(stat, np.nanstd)(x))


def nan_reduce(fn, a, axis=-1):
    """Apply a nan-aware numpy reduction without empty-slice warnings."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(a, axis=axis)


def fmt_value(name: str, val: float, stat: str | None = None) -> str:
    """'-' for NaN; peak/trough steps as integers; else places by magnitude (0 at 100 and above,
    1 from 10, 2 from 1, 3 below), so dB prints with one decimal and reflectance with three."""
    if not np.isfinite(val):
        return "-"
    if stat in ("peak", "trough"):
        return f"{val:.0f}"
    d = 0 if abs(val) >= 100 else 1 if abs(val) >= 10 else 2 if abs(val) >= 1 else 3
    return f"{val:.{d}f}"


def _cell(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, int | np.integer):
        return str(int(v))
    v = float(v)
    return f"{v:.2f}" if np.isfinite(v) else "-"


def series_table(
    values: dict[str, np.ndarray],
    steps: list[tuple[int, str]] | None,
    fmt: Callable[[str, float], str],
    extra: Mapping[str, Sequence] | None = None,
) -> str:
    """Named columns over the selected rows as the text table a sub-agent reads. `steps` gives
    each row's 1-indexed time step and label (None for static data); `extra` adds trailing
    columns such as valid pixel counts."""
    cols = list(values)
    n = len(next(iter(values.values())))
    width = max(6, *(len(c) for c in cols))
    extra = extra or {}
    ew = {k: max(len(k), 5) for k in extra}
    tw = max(4, *(len(s) for _, s in steps)) if steps else 0
    head = f"{'t':>3}  {'time':<{tw}}  " if steps else ""
    head += " ".join(f"{c:>{width}}" for c in cols)
    head += "  " + " ".join(f"{k:>{ew[k]}}" for k in extra)
    lines = [head.rstrip()]
    for i in range(n):
        row = f"{steps[i][0]:>3}  {steps[i][1]:<{tw}}  " if steps else ""
        row += " ".join(fmt(c, float(values[c][i])).rjust(width) for c in cols)
        row += "  " + " ".join(_cell(extra[k][i]).rjust(ew[k]) for k in extra)
        lines.append(row.rstrip())
    return "\n".join(lines)
