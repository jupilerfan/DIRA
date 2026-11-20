# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import pytest

from dira.facts import files


def test_unsearchable_folder_does_not_hide_its_neighbors(tmp_path):
    tile = tmp_path / "tile.tif"
    tile.touch()
    private = tmp_path / "private"
    private.mkdir(mode=0o000)
    try:
        for path in (tmp_path, tmp_path / "*", tmp_path / "**" / "*.tif"):
            assert list(files(path)) == [tile]
    finally:
        private.chmod(0o700)


def test_folder_and_glob_keep_their_hidden_and_symlink_rules(tmp_path):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    (tiles / ".hidden.tif").touch()
    (tiles / "s2.tif").touch()
    alias = tmp_path / "alias"
    alias.symlink_to(tiles, target_is_directory=True)
    store = tmp_path / "cube"  # the metadata, not a .zarr extension, identifies a store
    store.mkdir()
    for i in range(100):
        (store / f"{i}.tif").touch()
    (store / ".zgroup").write_text('{"zarr_format":2}')
    link = tmp_path / "store-link"
    link.symlink_to(store, target_is_directory=True)

    assert set(files(tmp_path)) == {tiles / ".hidden.tif", tiles / "s2.tif", store, link}
    assert set(files(tmp_path / "**" / "*")) == {tiles / "s2.tif", alias / "s2.tif", store, link}
    assert set(files(tmp_path / "{id}" / ".*.tif")) == {p / ".hidden.tif" for p in (tiles, alias)}


@pytest.mark.parametrize("pattern", ["", "*/s2.tif", "**/s2.tif"])
def test_discovery_does_not_probe_every_file_for_zarr_metadata(tmp_path, monkeypatch, pattern):
    tiles = []
    for i in range(16):
        tile = tmp_path / str(i) / "s2.tif"
        tile.parent.mkdir()
        tile.touch()
        tiles.append(tile)
        for j in range(8):
            (tile.parent / f"{j}.json").touch()

    calls = []

    def counted(fn):
        def call(path, *args, **kwargs):
            if Path(path).is_relative_to(tmp_path):
                calls.append(path)
            return fn(path, *args, **kwargs)

        return call

    with monkeypatch.context() as m:
        for name in ("scandir", "listdir", "stat", "lstat"):
            m.setattr(os, name, counted(getattr(os, name)))
        assert sorted(files(tmp_path / pattern)) == sorted(tiles)
    # Allow two lookups per directory, regardless of how many sidecars each tile has.
    assert len(calls) <= 2 * (1 + len(tiles))
