# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""config.toml layers and the constants derived from the few knobs."""

import pytest

from dira import config


def test_layers_merge_and_round_trip(tmp_path, monkeypatch):
    user = tmp_path / "user.toml"
    user.write_text('[runner]\nname = "claude"\nlabeler_model = "sonnet"\n')
    monkeypatch.setattr(config, "USER_PATH", user)
    home = tmp_path / "dira"
    config.save(
        home,
        project={
            "image": "a.tif",
            "classes": ["x", "y"],
            "unit_m": 14,
            "labelers": 9,
            "max_iters": 3,
            "name": None,
        },
    )
    config.save(home, runner={"judge_model": "opus"}, advanced={"timeout_s": 60})
    cfg = config.load(home)
    assert cfg["runner"] == {
        "name": "claude",
        "labeler_model": "sonnet",
        "judge_model": "opus",
        "effort": "high",
    }
    assert cfg.project["unit_m"] == 14 and "encoder" not in cfg.project
    assert cfg.image == (tmp_path / "a.tif").resolve() and cfg.name == "a"  # the old key reads
    assert cfg.imagery == [cfg.image]
    assert cfg.run_root == home / "runs" / "a" and cfg.out_dir == home / "out" / "a"
    assert config.missing(cfg) == ["brief"] and "brief" not in cfg.project
    text = (home / "config.toml").read_text()
    assert "[project]" in text and 'classes = ["x", "y"]' in text and "[advanced]" in text
    assert "name" not in cfg.layers["project"]["project"]


def test_constants_for(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "none.toml")
    home = tmp_path / "dira"
    config.save(
        home,
        project={
            "image": "a.tif",
            "classes": ["x", "y"],
            "unit_m": 14,
            "labelers": 9,
            "max_iters": 3,
        },
        runner={"name": "copilot"},
    )
    k = config.constants_for(config.load(home))
    assert k["batch_size"] == 9 and k["workers"] == 9
    assert k["min_sep_m"] == 196 and k["n_max"] == 27 and k["usd_max"] is None
    assert k["model"] == "gpt-6-astra" == k["judge_model"] and k["runner"] == "copilot"
    assert k["iters_per_epoch"] == 3  # min(max_iters, 3)
    config.save(
        home,
        project={"budget_usd": 8.0, "labelers": 60, "max_iters": 2},
        runner={"judge_model": "gpt-x"},
        advanced={"effort": "medium"},
    )
    k = config.constants_for(config.load(home))
    assert k["usd_max"] == 8.0 and k["workers"] == config.MAX_WORKERS
    assert k["judge_model"] == "gpt-x" and k["effort"] == "medium" and k["iters_per_epoch"] == 2
    config.save(home, project={"iters_per_epoch": 0})
    assert config.constants_for(config.load(home))["iters_per_epoch"] == 0


def test_save_to_the_user_path_writes_the_machine_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "cfg" / "config.toml")
    config.save(config.USER_PATH.parent, runner={"name": "codex", "labeler_model": None})
    config.save(config.USER_PATH.parent, runner={"judge_model": "o4"})
    cfg = config.load(tmp_path / "dira")
    assert cfg["runner"]["name"] == "codex" and cfg["runner"]["judge_model"] == "o4"
    assert cfg.layers["user"] == {"runner": {"name": "codex", "judge_model": "o4"}}


def test_dumps_formats_every_value_type():
    text = config.dumps(
        {"a": {"s": 'q"uote', "b": True, "i": 3, "f": 2.5, "l": ["x", 1]}, "n": {"sub": {"k": "v"}}}
    )
    assert text.splitlines()[0] == "[a]" and 's = "q\\"uote"' in text and "b = true" in text
    assert 'l = ["x", 1]' in text and "[n.sub]" in text


def test_name_is_a_plain_folder(tmp_path):
    for bad in ("../x", "a/b", "..", "a\\b"):
        with pytest.raises(ValueError, match="plain folder name"):
            config.Config(tmp_path, {"project": {"imagery": ["x.tif"], "name": bad}}).name
    assert config.Config(tmp_path, {"project": {"imagery": ["x.tif"], "name": ""}}).name == "x"
    with pytest.raises(ValueError, match="plain folder name"):
        config.Config(tmp_path, {"project": {"imagery": ["...tif"]}}).run_root


@pytest.mark.parametrize("old", ["cell", "block"])
def test_old_cell_and_block_keys_load_and_save_as_tiles(tmp_path, monkeypatch, old):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "user.toml")
    home = tmp_path / "dira"
    home.mkdir()
    (home / "config.toml").write_text(
        f'[project]\nimage = "a.tif"\n{old}_m = 640\n[ablation]\nholdout_{old}s = [3]\n'
    )
    cfg = config.load(home)
    assert cfg.project["tile_m"] == 640 and cfg["ablation"]["holdout_tiles"] == [3]
    config.save(home, project={"labelers": 4})
    assert old not in (home / "config.toml").read_text()


def test_unknown_advanced_keys_and_the_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "none.toml")
    home = tmp_path / "dira"
    project = {"imagery": ["a.tif", "tiles/*.tif"], "classes": ["x", "y"], "max_iters": 6}
    config.save(home, project=project, advanced={"early_stop": False, "timeuot_s": 9})
    cfg = config.load(home)
    assert cfg.imagery == [(tmp_path / "a.tif").resolve(), (tmp_path / "tiles/*.tif").resolve()]
    with pytest.raises(ValueError, match="unknown \\[advanced\\] keys: timeuot_s"):
        config.constants_for(cfg)
    trial = config.trial(cfg, labelers=3, effort="low")
    assert (trial.name, trial.project["max_iters"], trial.project["labelers"]) == ("a-trial", 2, 3)
    assert trial.project["iters_per_epoch"] == 1 and trial["runner"]["effort"] == "low"
    assert cfg.project["max_iters"] == 6  # the big run's settings stay
    with pytest.raises(ValueError, match="2 iterations or more"):
        config.trial(cfg, iters=1)
