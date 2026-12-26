"""Run Optuna hyperparameter optimization on a Fetch manipulation task.

Example
-------
python tune.py --env FetchPush-v4 --algo tqc --her --trials 10 --steps 50000
"""
from __future__ import annotations

import argparse

from robot_arm_rl.algos import ALGOS
from robot_arm_rl.tuning import run_optuna_study


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna hyperparameter tuning for Fetch RL.")
    p.add_argument("--config", default=None, help="Optional base YAML preset")
    p.add_argument("--env", default="FetchReach-v4")
    p.add_argument("--algo", choices=sorted(ALGOS.keys()), default="sac")
    p.add_argument("--her", action="store_true", help="Enable HER during tuning")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--steps", type=int, default=50_000, help="Timesteps per trial")
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=15)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--study-name", default=None)
    p.add_argument("--out-dir", default="runs/optuna")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.her and args.algo == "ppo":
        raise SystemExit("HER requires an off-policy algorithm (sac, td3, tqc, or ddpg).")

    study, best_yaml = run_optuna_study(
        base_config_path=args.config,
        env_id=args.env,
        algo=args.algo,
        her_enabled=args.her,
        n_trials=args.trials,
        trial_timesteps=args.steps,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        n_envs=args.n_envs,
        seed=args.seed,
        study_name=args.study_name,
        out_dir=args.out_dir,
    )
    print(f"Best trial #{study.best_trial.number}: success_rate={study.best_value:.1%}")
    print(f"Best params: {study.best_trial.params}")
    print(f"Exported best config to {best_yaml}")


if __name__ == "__main__":
    main()
