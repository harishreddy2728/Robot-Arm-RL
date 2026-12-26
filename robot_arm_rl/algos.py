"""Algorithm registry, HER configuration, and model build/load/resume helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sb3_contrib import TQC
from stable_baselines3 import DDPG, PPO, SAC, TD3, HerReplayBuffer
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from robot_arm_rl.config import ExperimentConfig
from robot_arm_rl.networks import MultiModalGoalExtractor

ALGOS: dict[str, type[BaseAlgorithm]] = {
    "sac": SAC,
    "td3": TD3,
    "tqc": TQC,
    "ddpg": DDPG,
    "ppo": PPO,
}

OFF_POLICY_ALGOS = {"sac", "td3", "tqc", "ddpg"}


def build_model(
    cfg: ExperimentConfig,
    env: VecEnv,
    tensorboard_log: str | Path | None = None,
) -> BaseAlgorithm:
    """Instantiate an SB3 / sb3-contrib algorithm from ``ExperimentConfig``."""
    algo_name = cfg.algo.name.lower()
    if algo_name not in ALGOS:
        raise ValueError(f"Unsupported algorithm: {algo_name}")
    algo_cls = ALGOS[algo_name]

    policy_kwargs: dict[str, Any] = {"net_arch": list(cfg.algo.net_arch)}
    if cfg.wrappers.use_images:
        policy_kwargs["features_extractor_class"] = MultiModalGoalExtractor
        policy_kwargs["features_extractor_kwargs"] = {"features_dim": cfg.algo.features_dim}

    kwargs: dict[str, Any] = {
        "policy": "MultiInputPolicy",
        "env": env,
        "learning_rate": cfg.algo.learning_rate,
        "gamma": cfg.algo.gamma,
        "seed": cfg.train.seed,
        "verbose": 1,
        "device": cfg.train.device,
        "tensorboard_log": str(tensorboard_log) if tensorboard_log is not None else None,
        "policy_kwargs": policy_kwargs,
    }

    if algo_name in OFF_POLICY_ALGOS:
        learning_starts = cfg.algo.learning_starts
        if cfg.her.enabled:
            # HER cannot sample before at least one full episode finishes across VecEnv workers
            min_her_starts = max(1, env.num_envs) * 50 + 10
            if learning_starts < min_her_starts:
                learning_starts = min_her_starts
        kwargs.update(
            batch_size=cfg.algo.batch_size,
            buffer_size=cfg.algo.buffer_size,
            learning_starts=learning_starts,
            tau=cfg.algo.tau,
            train_freq=cfg.algo.train_freq,
            gradient_steps=cfg.algo.gradient_steps,
        )
        if algo_name in {"sac", "tqc"}:
            kwargs["ent_coef"] = cfg.algo.ent_coef
        if algo_name == "tqc":
            kwargs["top_quantiles_to_drop_per_net"] = cfg.algo.top_quantiles_to_drop_per_net
            policy_kwargs["n_quantiles"] = cfg.algo.n_quantiles

        if cfg.her.enabled:
            kwargs.update(
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs={
                    "n_sampled_goal": cfg.her.n_sampled_goal,
                    "goal_selection_strategy": cfg.her.goal_selection_strategy,
                },
            )
    else:  # PPO
        kwargs.update(
            n_steps=cfg.algo.n_steps,
            batch_size=cfg.algo.batch_size,
            n_epochs=cfg.algo.n_epochs,
            clip_range=cfg.algo.clip_range,
            gae_lambda=cfg.algo.gae_lambda,
        )

    return algo_cls(**kwargs)


def load_model(
    model_path: str | Path,
    algo_name: str,
    env: Any = None,
    env_id: str | None = None,
    use_images: bool = False,
    image_size: int = 84,
    device: str = "auto",
) -> BaseAlgorithm:
    """Load a saved SB3 / sb3-contrib checkpoint.

    When loading a model saved with ``HerReplayBuffer`` without an active ``env``,
    pass ``env_id`` so a lightweight dummy environment can be attached automatically.
    """
    key = algo_name.lower()
    if key not in ALGOS:
        raise ValueError(f"Unsupported algorithm: {algo_name}")

    created_env = None
    if env is None and env_id is not None:
        from stable_baselines3.common.vec_env import DummyVecEnv
        from robot_arm_rl.config import WrapperConfig
        from robot_arm_rl.envs import make_single_env

        wcfg = WrapperConfig(use_images=use_images, image_size=image_size)
        created_env = DummyVecEnv([lambda: make_single_env(env_id, wrappers=wcfg, for_eval=True)])
        env = created_env

    try:
        return ALGOS[key].load(str(model_path), env=env, device=device)
    finally:
        if created_env is not None:
            created_env.close()
