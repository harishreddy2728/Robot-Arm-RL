"""Tests for configuration loading, validation, and run path resolution."""
from pathlib import Path

import pytest

from robot_arm_rl.config import ExperimentConfig, load_config


def test_default_config_validates():
    cfg = ExperimentConfig()
    cfg.validate()
    assert cfg.algo.name == "sac"
    assert cfg.run_dir() == Path("runs/FetchReach-v4/sac/seed0")


def test_her_with_ppo_raises():
    with pytest.raises(ValueError, match="HER requires an off-policy algorithm"):
        load_config(overrides={"algo": {"name": "ppo"}, "her": {"enabled": True}})


def test_yaml_presets_load_and_validate():
    configs_dir = Path(__file__).resolve().parent.parent / "configs"
    yaml_files = sorted(configs_dir.glob("*.yaml"))
    assert len(yaml_files) >= 5
    for path in yaml_files:
        cfg = load_config(path)
        assert cfg.env.env_id.startswith("Fetch")


def test_overrides_and_run_tag():
    cfg = load_config(
        overrides={
            "env": {"env_id": "FetchPickAndPlace-v4"},
            "algo": {"name": "tqc"},
            "her": {"enabled": True},
            "wrappers": {"curriculum": True, "domain_randomization": True},
            "train": {"seed": 3},
        }
    )
    assert cfg.run_tag() == "tqc_her_curr_dr"
    assert cfg.run_dir() == Path("runs/FetchPickAndPlace-v4/tqc_her_curr_dr/seed3")
