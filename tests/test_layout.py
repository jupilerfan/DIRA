# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Import rules: the package never imports the tests, torch or xgboost at module level; samplers
and the memory, quadtree, dataset and layout leaves stay small."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEVER_AT_TOP = {"tests", "torch", "xgboost"}
SAMPLER_IMPORTS = {"dira.project", "dira.quadtree", "dira.dataset"}
LEAVES = {
    "dira/memory.py": {"dira.quadtree", "dira.dataset"},
    "dira/quadtree.py": {"dira.dataset"},
    "dira/dataset.py": set(),
    "dira/layout.py": set(),
}


def imports(path: Path) -> list[tuple[str, bool]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out += [(a.name, node.col_offset == 0) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.module, node.col_offset == 0))
    return out


def test_no_heavy_or_test_imports_at_module_level():
    offenders = [
        f"{path.relative_to(ROOT)} -> {mod}"
        for path in (ROOT / "dira").rglob("*.py")
        for mod, top in imports(path)
        if top and mod.split(".")[0] in NEVER_AT_TOP
    ]
    assert offenders == []


def test_samplers_stay_pure():
    offenders = [
        f"{path.name}: {mod}"
        for path in (ROOT / "dira" / "samplers").glob("*.py")
        for mod, _ in imports(path)
        if mod.startswith("dira")
        and mod not in SAMPLER_IMPORTS
        and not mod.startswith("dira.samplers")
    ]
    assert offenders == []


def test_memory_and_quadtree_stay_leaves():
    for rel, allowed in LEAVES.items():
        mods = {m for m, _ in imports(ROOT / rel) if m.split(".")[0] == "dira"}
        assert mods <= allowed, (rel, mods)
