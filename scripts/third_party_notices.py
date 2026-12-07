# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.metadata as md
from pathlib import Path

HEADER = """# Third-party notices

DIRA installs these packages from PyPI when you install it. It does not ship their code.
Each package is available under its own license, listed here as its metadata states it.
Some wheels bundle native libraries under their own licenses: rasterio bundles GDAL,
pyproj bundles PROJ, and shapely bundles GEOS (LGPL-2.1).
Dev tools such as Ruff and pytest are left out. `make requirements` writes this file.

| Package | Version | License |
|---|---|---|
"""

NOT_INSTALLED_HERE = {
    "httpx2-jsfetch": "BSD-3-Clause",
    "pywin32": "PSF-2.0",
    "tzdata": "Apache-2.0",
}


def runtime_packages():
    lines = Path("requirements.txt").read_text().splitlines()
    return [line.split(";")[0].strip().split("==") for line in lines if "==" in line]


def license_of(name):
    if name in NOT_INSTALLED_HERE:
        return NOT_INSTALLED_HERE[name]
    meta = md.metadata(name)
    if meta.get("License-Expression"):
        return meta["License-Expression"]
    classifiers = [
        c.split("::")[-1].strip()
        for c in meta.get_all("Classifier") or []
        if c.startswith("License ::") and "OSI Approved ::" in c
    ]
    return " OR ".join(classifiers)


def main():
    rows = [
        f"| `{name}` | {version} | {license_of(name)} |" for name, version in runtime_packages()
    ]
    print(HEADER + "\n".join(rows))


if __name__ == "__main__":
    main()
