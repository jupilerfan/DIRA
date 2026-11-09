# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""config.toml layers and the settings derived from the few knobs."""

import sys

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
            "imagery": ["a.tif"],
            "classes": ["x", "y"],
            "unit_m": 14,
            "labelers": 9,
            "max_iters": 3,
            "name": None,
        },
    )
    config.save(home, runner={"effort": "low"}, advanced={"timeout_s": 60})
    cfg = config.load(home)
    assert cfg["runner"] == {"name": "claude", "labeler_model": "sonnet", "effort": "low"}
    assert cfg.project["unit_m"] == 14 and "encoder" not in cfg.project
    assert cfg.image == (tmp_path / "a.tif").resolve() and cfg.name == "a"
    assert cfg.imagery == [cfg.image]
    assert cfg.run_root == home / "runs" / "a" and cfg.out_dir == home / "out" / "a"
    assert config.missing(cfg) == []
    text = (home / "config.toml").read_text()
    assert "[project]" in text and 'classes = ["x", "y"]' in text and "[advanced]" in text
    assert "name" not in cfg.layers["project"]["project"]


def test_settings_for(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "none.toml")
    home = tmp_path / "dira"
    config.save(
        home,
        project={
            "imagery": ["a.tif"],
            "classes": ["x", "y"],
            "unit_m": 14,
            "labelers": 9,
            "max_iters": 3,
        },
        runner={"name": "copilot"},
    )
    settings = config.settings_for(config.load(home))
    assert settings["batch_size"] == 9 and settings["workers"] == 9
    assert settings["min_sep_m"] == 196 and settings["n_max"] == 27 and settings["eps"] == 0.01
    assert settings["model"] == "gpt-6-astra" and settings["runner"] == "copilot"
    config.save(
        home,
        project={"labelers": 60, "max_iters": 2},
        runner={"labeler_model": "gpt-x"},
        advanced={"effort": "medium"},
    )
    settings = config.settings_for(config.load(home))
    assert (
        settings["workers"] == config.MAX_WORKERS
        and settings["model"] == "gpt-x"
        and settings["effort"] == "medium"
    )


def test_save_to_the_user_path_writes_the_machine_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "cfg" / "config.toml")
    config.save(config.USER_PATH.parent, runner={"name": "codex", "labeler_model": None})
    config.save(config.USER_PATH.parent, runner={"effort": "low"})
    cfg = config.load(tmp_path / "dira")
    assert cfg["runner"]["name"] == "codex" and cfg["runner"]["effort"] == "low"
    assert cfg.layers["user"] == {"runner": {"name": "codex", "effort": "low"}}


def test_dumps_formats_every_value_type():
    text = config.dumps(
        {
            "a": {"s": 'q"uote', "b": True, "i": 3, "f": 2.5, "l": ["x", 1]},
            "n": {"sub": {"settings": "v"}},
        }
    )
    assert text.splitlines()[0] == "[a]" and 's = "q\\"uote"' in text and "b = true" in text
    assert 'l = ["x", 1]' in text and "[n.sub]" in text


def test_name_is_a_plain_folder(tmp_path):
    for bad in ("../x", "a/b", "..", "a\\b"):
        with pytest.raises(ValueError, match="plain folder name"):
            config.Config(tmp_path, {"project": {"imagery": ["x.tif"], "name": bad}}).name
    assert config.Config(tmp_path, {"project": {"imagery": ["x.tif"], "name": ""}}).name == "x"
    dots = config.Config(tmp_path, {"project": {"imagery": ["...tif"]}})
    if sys.version_info < (3, 14):  # the stem of "...tif" is ".." before 3.14, "...tif" after
        with pytest.raises(ValueError, match="plain folder name"):
            dots.run_root
    else:
        assert dots.run_root.name == "...tif"


def test_unknown_advanced_keys_and_the_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "none.toml")
    home = tmp_path / "dira"
    project = {"imagery": ["a.tif", "tiles/*.tif"], "classes": ["x", "y"], "max_iters": 6}
    config.save(home, project=project, advanced={"early_stop": False, "timeuot_s": 9})
    cfg = config.load(home)
    assert cfg.imagery == [(tmp_path / "a.tif").resolve(), (tmp_path / "tiles/*.tif").resolve()]
    with pytest.raises(ValueError, match="unknown \\[advanced\\] keys: timeuot_s"):
        config.settings_for(cfg)
    trial = config.trial(cfg, labelers=3, effort="low")
    assert (trial.name, trial.project["max_iters"], trial.project["labelers"]) == ("a-trial", 2, 3)
    assert trial["runner"]["effort"] == "low"
    assert cfg.project["max_iters"] == 6  # the big run's settings stay
    with pytest.raises(ValueError, match="2 iterations or more"):
        config.trial(cfg, iters=1)
    big = {"batch_size": 200, "n_max": 5000, "early_stop": False}
    config.save(tmp_path / "big", project=project, advanced=big)
    settings = config.settings_for(config.trial(config.load(tmp_path / "big")))
    assert (settings["batch_size"], settings["n_max"], settings["early_stop"]) == (
        2,
        4,
        False,
    )  # sized by the trial


def test_capabilities_keep_known_names_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_PATH", tmp_path / "none.toml")
    home = tmp_path / "dira"
    project = {"imagery": ["a.tif"], "classes": ["x", "y"]}
    config.save(home, project=project, labeler={"capabilities": ["notes", "web"]})
    settings = config.settings_for(config.load(home))
    assert settings["labeler_capabilities"] == ["web", "notes"] and settings[
        "sampler_capabilities"
    ] == ["web"]
    typo = {"labeler": {"capabilities": []}, "advanced": {"labeler_capabilities": ["memroy"]}}
    for bad in ({"labeler": {"capabilities": ["web", "browse"]}}, typo):
        config.save(home, **bad)
        with pytest.raises(ValueError, match="capabilities must list some of web, memory, notes"):
            config.settings_for(config.load(home))
    config.save(tmp_path / "s", project=project, sampler={"capabilities": ["notes"]})
    with pytest.raises(ValueError, match=r"\[sampler\] capabilities must list some of web:"):
        config.settings_for(config.load(tmp_path / "s"))
