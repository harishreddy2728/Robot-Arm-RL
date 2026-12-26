"""Optuna hyperparameter optimization for Fetch RL algorithms."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import optuna
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed

from robot_arm_rl.algos import build_model
from robot_arm_rl.config import ExperimentConfig, load_config
from robot_arm_rl.envs import make_vec_env


class OptunaEvalCallback(EvalCallback):
    """EvalCallback that reports intermediate evaluation success rate to an Optuna trial."""

    def __init__(self, eval_env, trial: optuna.Trial, **kwargs):
        super().__init__(eval_env, **kwargs)
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _on_step(self) -> bool:
        continue_training = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_idx += 1
            if hasattr(self, "evaluations_successes") and self.evaluations_successes:
                score = float(np.mean(self.evaluations_successes[-1]))
            else:
                score = float(self.last_mean_reward)
            self.trial.report(score, self.eval_idx)
            if self.trial.should_prune():
                self.is_pruned = True
                return False
        return continue_training


def _sample_hyperparams(trial: optuna.Trial, algo: str, her_enabled: bool) -> dict[str, dict[str, Any]]:
    net_choice = trial.suggest_categorical("net_arch", ["256x2", "256x3", "400x300"])
    net_map = {"256x2": [256, 256], "256x3": [256, 256, 256], "400x300": [400, 300]}

    algo_params: dict[str, Any] = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "gamma": trial.suggest_categorical("gamma", [0.95, 0.98, 0.99]),
        "net_arch": net_map[net_choice],
    }

    if algo in {"sac", "td3", "tqc", "ddpg"}:
        algo_params.update(
            {
                "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
                "tau": trial.suggest_categorical("tau", [0.005, 0.02, 0.05]),
                "gradient_steps": trial.suggest_categorical("gradient_steps", [1, 2]),
            }
        )
        if algo == "tqc":
            algo_params["top_quantiles_to_drop_per_net"] = trial.suggest_int("top_quantiles_to_drop", 1, 5)
    else:
        algo_params.update(
            {
                "n_steps": trial.suggest_categorical("n_steps", [1024, 2048]),
                "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
                "gae_lambda": trial.suggest_categorical("gae_lambda", [0.9, 0.95, 0.98]),
            }
        )

    overrides: dict[str, dict[str, Any]] = {"algo": algo_params}
    if her_enabled and algo != "ppo":
        overrides["her"] = {
            "n_sampled_goal": trial.suggest_categorical("n_sampled_goal", [2, 4, 8]),
            "goal_selection_strategy": trial.suggest_categorical("goal_selection_strategy", ["future", "episode"]),
        }
    return overrides


def run_optuna_study(
    base_config_path: str | Path | None,
    env_id: str,
    algo: str,
    her_enabled: bool,
    n_trials: int = 12,
    trial_timesteps: int = 50_000,
    eval_freq: int = 10_000,
    eval_episodes: int = 15,
    n_envs: int = 4,
    seed: int = 0,
    study_name: str | None = None,
    out_dir: str | Path = "runs/optuna",
) -> tuple[optuna.Study, Path]:
    """Run an Optuna study and export the best configuration to YAML."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    name = study_name or f"{env_id}_{algo}{'_her' if her_enabled else ''}"
    storage = f"sqlite:///{(out_path / f'{name}.db').as_posix()}"

    def objective(trial: optuna.Trial) -> float:
        sampled = _sample_hyperparams(trial, algo=algo, her_enabled=her_enabled)
        sampled["env"] = {"env_id": env_id, "n_envs": n_envs}
        sampled["algo"]["name"] = algo
        sampled.setdefault("her", {})["enabled"] = her_enabled
        sampled["train"] = {
            "total_timesteps": trial_timesteps,
            "seed": seed + trial.number,
            "eval_freq": eval_freq,
            "eval_episodes": eval_episodes,
            "out_dir": str(out_path / name / f"trial_{trial.number}"),
        }

        cfg: ExperimentConfig = load_config(base_config_path, overrides=sampled)
        set_random_seed(cfg.train.seed)

        env = make_vec_env(cfg, for_eval=False, seed_offset=0)
        eval_env = make_vec_env(cfg, for_eval=True, seed_offset=10_000)

        try:
            model = build_model(cfg, env=env, tensorboard_log=None)
            cb = OptunaEvalCallback(
                eval_env,
                trial=trial,
                eval_freq=max(1, eval_freq // cfg.env.n_envs),
                n_eval_episodes=eval_episodes,
                deterministic=True,
                verbose=0,
            )
            model.learn(total_timesteps=trial_timesteps, callback=cb, progress_bar=False)
            if cb.is_pruned:
                raise optuna.TrialPruned()
            if hasattr(cb, "evaluations_successes") and cb.evaluations_successes:
                return float(np.mean(cb.evaluations_successes[-1]))
            return float(cb.last_mean_reward)
        finally:
            env.close()
            eval_env.close()

    study = optuna.create_study(
        study_name=name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials)

    best_overrides = _sample_hyperparams(optuna.trial.FixedTrial(study.best_trial.params), algo=algo, her_enabled=her_enabled)
    best_overrides["env"] = {"env_id": env_id, "n_envs": n_envs}
    best_overrides["algo"]["name"] = algo
    best_overrides.setdefault("her", {})["enabled"] = her_enabled
    best_cfg = load_config(base_config_path, overrides=best_overrides)
    best_yaml = out_path / f"{name}_best.yaml"
    best_cfg.save_yaml(best_yaml)
    return study, best_yaml
