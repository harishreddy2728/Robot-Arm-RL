"""Train an RL agent on a Gymnasium-Robotics Fetch task.

Supports YAML config presets, CLI overrides, vectorized environments,
SAC / TD3 / TQC / DDPG + HER, PPO, curriculum learning, domain randomization,
reward shaping, action smoothing, multimodal vision inputs, and checkpoint resume.

Examples
--------
# Config-driven training (recommended)
python train.py --config configs/fetch_pick_place_tqc_her.yaml --seed 0

# Quick CLI override (backward-compatible)
python train.py --env FetchReach-v4 --algo sac --her --steps 50000 --seed 0

# Curriculum + Domain Randomization + Reward Shaping
python train.py --config configs/fetch_pick_place_curriculum.yaml --steps 500000
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed

from robot_arm_rl.algos import ALGOS, build_model, load_model
from robot_arm_rl.callbacks import CurriculumCallback, SuccessMetricsCallback
from robot_arm_rl.config import ExperimentConfig, load_config, save_run_metadata
from robot_arm_rl.envs import make_vec_env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Fetch robot arm RL policy.")
    p.add_argument("--config", type=str, default=None, help="Path to YAML preset in configs/")
    p.add_argument("--env", default=None, help="Gymnasium-Robotics Fetch env ID")
    p.add_argument("--algo", choices=sorted(ALGOS.keys()), default=None)
    p.add_argument("--her", dest="her", action="store_true", default=None, help="Enable HER")
    p.add_argument("--no-her", dest="her", action="store_false", help="Disable HER")
    p.add_argument("--steps", type=int, default=None, help="Total environment timesteps")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-envs", type=int, default=None, help="Parallel environments count")
    p.add_argument("--vec-env", choices=["dummy", "subproc"], default=None)
    p.add_argument("--eval-freq", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--checkpoint-freq", type=int, default=None)
    p.add_argument("--out", default=None, help="Root output directory (default: runs)")
    p.add_argument("--run-name", default=None, help="Optional custom tag under runs/<env>/")
    p.add_argument("--device", default=None)
    p.add_argument("--curriculum", action="store_true", default=None)
    p.add_argument("--domain-rand", action="store_true", default=None)
    p.add_argument("--reward-shaping", type=float, default=None, help="Initial dense reward weight")
    p.add_argument("--action-smoothing", type=float, default=None, help="EMA smoothing in [0, 1)")
    p.add_argument("--obs-noise", type=float, default=None, help="Gaussian obs noise std")
    p.add_argument("--use-images", action="store_true", default=None, help="Enable RGB CNN + state fusion")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint .zip path to resume training from")
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm/rich progress bar")
    return p.parse_args(argv)


def _args_to_overrides(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    overrides: dict[str, dict[str, Any]] = {
        "env": {},
        "algo": {},
        "her": {},
        "wrappers": {},
        "train": {},
    }
    if args.env is not None:
        overrides["env"]["env_id"] = args.env
    if args.n_envs is not None:
        overrides["env"]["n_envs"] = args.n_envs
    if args.vec_env is not None:
        overrides["env"]["vec_env_type"] = args.vec_env

    if args.algo is not None:
        overrides["algo"]["name"] = args.algo
    if args.her is not None:
        overrides["her"]["enabled"] = args.her

    if args.curriculum is not None:
        overrides["wrappers"]["curriculum"] = args.curriculum
    if args.domain_rand is not None:
        overrides["wrappers"]["domain_randomization"] = args.domain_rand
    if args.reward_shaping is not None:
        overrides["wrappers"]["reward_shaping_weight"] = args.reward_shaping
    if args.action_smoothing is not None:
        overrides["wrappers"]["action_smoothing"] = args.action_smoothing
    if args.obs_noise is not None:
        overrides["wrappers"]["obs_noise_std"] = args.obs_noise
    if args.use_images is not None:
        overrides["wrappers"]["use_images"] = args.use_images

    if args.steps is not None:
        overrides["train"]["total_timesteps"] = args.steps
    if args.seed is not None:
        overrides["train"]["seed"] = args.seed
    if args.eval_freq is not None:
        overrides["train"]["eval_freq"] = args.eval_freq
    if args.eval_episodes is not None:
        overrides["train"]["eval_episodes"] = args.eval_episodes
    if args.checkpoint_freq is not None:
        overrides["train"]["checkpoint_freq"] = args.checkpoint_freq
    if args.out is not None:
        overrides["train"]["out_dir"] = args.out
    if args.run_name is not None:
        overrides["train"]["run_name"] = args.run_name
    if args.device is not None:
        overrides["train"]["device"] = args.device
    return overrides


def run_training(cfg: ExperimentConfig, resume_path: str | None = None, progress_bar: bool = True) -> Path:
    set_random_seed(cfg.train.seed)
    out_dir = cfg.run_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_run_metadata(out_dir, cfg)

    env = make_vec_env(cfg, for_eval=False, seed_offset=0)
    eval_env = make_vec_env(cfg, for_eval=True, seed_offset=1000)

    try:
        if resume_path is not None:
            model = load_model(resume_path, algo_name=cfg.algo.name, env=env, device=cfg.train.device)
            rb_candidate = Path(resume_path).with_name("replay_buffer.pkl")
            if rb_candidate.exists() and hasattr(model, "load_replay_buffer"):
                model.load_replay_buffer(rb_candidate)
            reset_num_timesteps = False
        else:
            model = build_model(cfg, env=env, tensorboard_log=out_dir / "tb")
            reset_num_timesteps = True

        n_envs = max(1, cfg.env.n_envs)
        effective_eval_freq = cfg.train.eval_freq
        if effective_eval_freq > cfg.train.total_timesteps:
            effective_eval_freq = max(1, cfg.train.total_timesteps // 2)
        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=str(out_dir),
            log_path=str(out_dir),
            eval_freq=max(1, effective_eval_freq // n_envs),
            n_eval_episodes=cfg.train.eval_episodes,
            deterministic=True,
        )
        callbacks = [eval_cb, SuccessMetricsCallback(log_freq=max(500, cfg.train.eval_freq // 4))]

        if cfg.train.checkpoint_freq > 0:
            ckpt_dir = out_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            callbacks.append(
                CheckpointCallback(
                    save_freq=max(1, cfg.train.checkpoint_freq // n_envs),
                    save_path=str(ckpt_dir),
                    name_prefix="ckpt",
                    save_replay_buffer=cfg.train.save_replay_buffer,
                )
            )

        if cfg.wrappers.curriculum or cfg.wrappers.reward_shaping_weight > 0.0:
            callbacks.append(CurriculumCallback(total_timesteps=cfg.train.total_timesteps))

        use_progress = progress_bar
        if use_progress:
            try:
                import rich  # noqa: F401
                import tqdm  # noqa: F401
            except ImportError:
                use_progress = False

        model.learn(
            total_timesteps=cfg.train.total_timesteps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=use_progress,
        )
        model.save(out_dir / "final_model")
        if cfg.train.save_replay_buffer and hasattr(model, "save_replay_buffer"):
            model.save_replay_buffer(out_dir / "replay_buffer")
        print(f"Done. Results saved to {out_dir}")
        return out_dir
    finally:
        env.close()
        eval_env.close()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=_args_to_overrides(args))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    run_training(cfg, resume_path=args.resume, progress_bar=not args.no_progress)


if __name__ == "__main__":
    main()
