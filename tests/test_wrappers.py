"""Tests for Fetch environment wrappers (smoothing, shaping, noise, DR, curriculum, pixels)."""
import numpy as np

from robot_arm_rl.config import WrapperConfig
from robot_arm_rl.envs import make_single_env, resolve_fetch_env_id
from robot_arm_rl.wrappers import (
    ActionSmoothingWrapper,
    CurriculumDifficultyWrapper,
    DomainRandomizationWrapper,
    MultiModalPixelWrapper,
    ObservationNoiseWrapper,
    RewardShapingWrapper,
)


def test_resolve_fetch_env_id():
    assert resolve_fetch_env_id("FetchReach-v4") == "FetchReach-v4"
    assert resolve_fetch_env_id("FetchReach-v4", reward_type="dense") == "FetchReachDense-v4"


def test_action_smoothing_and_jerk():
    env = make_single_env("FetchReach-v4", seed=0, wrappers=WrapperConfig(action_smoothing=0.5, smoothness_penalty=0.05))
    env.reset(seed=0)
    _, reward, _, _, info = env.step(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert "action_jerk" in info
    assert info["action_jerk"] > 0.0
    assert reward <= 0.0
    env.close()


def test_reward_shaping_anneals_and_preserves_compute_reward():
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    base = gym.make("FetchPush-v4")
    env = RewardShapingWrapper(base, initial_weight=0.5, final_weight=0.0, grasp_bonus=0.05)
    env.reset(seed=0)
    assert np.isclose(env.current_weight, 0.5)

    obs, reward, _, _, info = env.step(env.action_space.sample())
    assert "shaped_weight" in info
    assert np.isclose(info["shaped_weight"], 0.5)
    assert isinstance(env.compute_reward(obs["achieved_goal"], obs["desired_goal"], info), (float, np.floating, np.ndarray))

    env.set_progress(1.0)
    assert np.isclose(env.current_weight, 0.0)
    env.close()


def test_domain_randomization_scales_and_restores():
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    base = gym.make("FetchPickAndPlace-v4")
    nom_mass = base.unwrapped.model.body("object0").mass.copy()

    dr = DomainRandomizationWrapper(base, mass_range=(2.0, 2.0), friction_range=(0.5, 0.5), enabled=True)
    dr.reset(seed=0)
    assert np.allclose(base.unwrapped.model.body("object0").mass, nom_mass * 2.0)

    dr.restore_nominal()
    assert np.allclose(base.unwrapped.model.body("object0").mass, nom_mass)
    dr.close()


def test_curriculum_scales_ranges():
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    base = gym.make("FetchPush-v4")
    nom_obj = base.unwrapped.obj_range
    nom_tgt = base.unwrapped.target_range

    curr = CurriculumDifficultyWrapper(base, min_scale=0.4)
    curr.reset(seed=0)
    assert np.isclose(base.unwrapped.obj_range, min(nom_obj, max(0.09, nom_obj * 0.4)))
    assert np.isclose(base.unwrapped.target_range, nom_tgt * 0.4)

    curr.set_progress(1.0)
    curr.reset(seed=1)
    assert np.isclose(base.unwrapped.obj_range, nom_obj)
    assert np.isclose(base.unwrapped.target_range, nom_tgt)
    curr.close()


def test_observation_noise_and_multimodal_pixels():
    wcfg = WrapperConfig(obs_noise_std=0.01, use_images=True, image_size=64)
    env = make_single_env("FetchReach-v4", seed=0, wrappers=wcfg)
    obs, _ = env.reset(seed=0)
    assert "image" in obs
    assert obs["image"].shape == (3, 64, 64)
    assert obs["image"].dtype == np.uint8
    env.close()
