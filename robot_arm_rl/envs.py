"""Environment factory, automatic Fetch registration, and vectorized env builders."""
from __future__ import annotations

from typing import Callable

import gymnasium as gym
import gymnasium_robotics
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from robot_arm_rl.config import ExperimentConfig, WrapperConfig
from robot_arm_rl.wrappers import (
    ActionSmoothingWrapper,
    CurriculumDifficultyWrapper,
    DomainRandomizationWrapper,
    MultiModalPixelWrapper,
    ObservationNoiseWrapper,
    RewardShapingWrapper,
)

gym.register_envs(gymnasium_robotics)


def resolve_fetch_env_id(env_id: str, reward_type: str = "sparse") -> str:
    """Resolve Fetch env ID, supporting Dense variant selection and version fallback."""
    target_id = env_id
    if reward_type == "dense" and "Dense" not in env_id and "-v" in env_id:
        base, ver = env_id.rsplit("-v", 1)
        candidate = f"{base}Dense-v{ver}"
        if candidate in gym.registry:
            target_id = candidate

    if target_id in gym.registry:
        return target_id

    stem = target_id.split("-v")[0]
    matches = sorted(k for k in gym.registry if k.startswith(f"{stem}-v"))
    if matches:
        return matches[-1]
    raise ValueError(f"Unknown Gymnasium-Robotics environment '{env_id}'.")


def make_single_env(
    env_id: str,
    seed: int = 0,
    wrappers: WrapperConfig | None = None,
    reward_type: str = "sparse",
    render_mode: str | None = None,
    for_eval: bool = False,
) -> gym.Env:
    """Create a single wrapped Fetch environment."""
    resolved_id = resolve_fetch_env_id(env_id, reward_type=reward_type)
    wcfg = wrappers or WrapperConfig()

    if render_mode is None and wcfg.use_images and wcfg.camera_name is None:
        render_mode = "rgb_array"

    env = gym.make(resolved_id, render_mode=render_mode)

    # Order matters: Monitor wraps raw/core wrappers so episode returns/successes are logged cleanly,
    # or wraps inside observation wrappers. Placing Monitor around core task wrappers ensures
    # `info["is_success"]` is recorded faithfully.
    if not for_eval:
        if wcfg.curriculum:
            env = CurriculumDifficultyWrapper(env, min_scale=wcfg.curriculum_min_scale)
        if wcfg.domain_randomization:
            env = DomainRandomizationWrapper(
                env,
                mass_range=wcfg.mass_range,
                friction_range=wcfg.friction_range,
                damping_range=wcfg.damping_range,
                enabled=True,
            )
        if wcfg.reward_shaping_weight > 0.0:
            env = RewardShapingWrapper(
                env,
                initial_weight=wcfg.reward_shaping_weight,
                final_weight=wcfg.reward_shaping_final_weight,
                grasp_bonus=wcfg.grasp_bonus,
            )
        if wcfg.action_smoothing > 0.0 or wcfg.smoothness_penalty > 0.0:
            env = ActionSmoothingWrapper(
                env,
                smoothing=wcfg.action_smoothing,
                smoothness_penalty=wcfg.smoothness_penalty,
            )

    if wcfg.obs_noise_std > 0.0 and not for_eval:
        env = ObservationNoiseWrapper(env, noise_std=wcfg.obs_noise_std)

    if wcfg.use_images:
        env = MultiModalPixelWrapper(
            env,
            image_size=wcfg.image_size,
            camera_name=wcfg.camera_name,
        )

    env = Monitor(env, info_keywords=("is_success",))
    env.reset(seed=seed)
    return env


def make_vec_env(
    cfg: ExperimentConfig,
    for_eval: bool = False,
    seed_offset: int = 0,
) -> VecEnv:
    """Build a vectorized Fetch environment (DummyVecEnv or SubprocVecEnv)."""
    n_envs = 1 if for_eval else cfg.env.n_envs
    base_seed = cfg.train.seed + seed_offset

    def _make_thunk(rank: int) -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            return make_single_env(
                env_id=cfg.env.env_id,
                seed=base_seed + rank,
                wrappers=cfg.wrappers,
                reward_type=cfg.env.reward_type,
                for_eval=for_eval,
            )

        return _init

    thunks = [_make_thunk(i) for i in range(n_envs)]
    if not for_eval and cfg.env.vec_env_type == "subproc" and n_envs > 1:
        vec_env: VecEnv = SubprocVecEnv(thunks)
    else:
        vec_env = DummyVecEnv(thunks)

    if cfg.algo.vec_normalize and not cfg.her.enabled:
        vec_env = VecNormalize(
            vec_env,
            training=not for_eval,
            norm_obs=True,
            norm_reward=not for_eval,
            clip_obs=10.0,
        )
    return vec_env
