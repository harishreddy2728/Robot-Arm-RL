"""Cross-platform multi-seed ablation & benchmark runner (Windows/Linux/macOS).

Example
-------
python run_experiments.py --env FetchPush-v4 --steps 500000 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

from robot_arm_rl.baselines import FetchIKController
from robot_arm_rl.config import load_config
from robot_arm_rl.plotting import export_summary_table, plot_learning_curves
from robot_arm_rl.robustness import evaluate_policy
from train import run_training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run multi-seed Fetch RL ablation suite.")
    p.add_argument("--env", default="FetchReach-v4")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--variants", nargs="+", default=["tqc_her", "sac_her", "sac", "ppo"])
    p.add_argument("--out", default="runs")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--no-progress", action="store_true")
    return p.parse_args(argv)


def _variant_overrides(variant: str, env_id: str, steps: int, seed: int, n_envs: int, out: str):
    if variant == "tqc_her":
        algo, her = "tqc", True
    elif variant == "sac_her":
        algo, her = "sac", True
    elif variant == "td3_her":
        algo, her = "td3", True
    elif variant == "sac":
        algo, her = "sac", False
    elif variant == "ppo":
        algo, her = "ppo", False
    else:
        raise ValueError(f"Unknown variant '{variant}'.")

    algo_cfg: dict = {
        "name": algo,
        "net_arch": [256, 256, 256] if algo in {"tqc", "sac", "td3"} else [256, 256],
    }
    if algo == "ppo":
        algo_cfg["n_steps"] = min(2048, max(64, steps // max(1, n_envs)))

    eval_freq = min(10_000, max(200, steps // 5))

    return {
        "env": {"env_id": env_id, "n_envs": n_envs},
        "algo": algo_cfg,
        "her": {"enabled": her},
        "train": {
            "total_timesteps": steps,
            "seed": seed,
            "eval_freq": eval_freq,
            "out_dir": out,
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # 1. Benchmark analytical IK baseline on the target task
    ik_ctrl = FetchIKController(env_id=args.env)
    ik_metrics = evaluate_policy(ik_ctrl, env_id=args.env, episodes=args.eval_episodes, policy_label="IK-Baseline")
    print(f"[Baseline] IK Controller on {args.env}: {ik_metrics['success_rate']:.1%} success")

    # 2. Run RL variants across seeds
    for seed in args.seeds:
        for variant in args.variants:
            print(f"\n=== Training {variant} | {args.env} | seed={seed} | steps={args.steps} ===")
            cfg = load_config(overrides=_variant_overrides(variant, args.env, args.steps, seed, args.n_envs, args.out))
            run_training(cfg, progress_bar=not args.no_progress)

    # 3. Plot curves & export Markdown/CSV summary
    env_dir = Path(args.out) / args.env
    results_dir = Path(args.results_dir)
    out_plot = results_dir / f"{args.env}.png"
    summaries = plot_learning_curves(
        env_dir=env_dir,
        out_path=out_plot,
        stat="mean",
        ci_mode="bootstrap",
        baselines={"IK Baseline": ik_metrics["success_rate"]},
    )
    md_path, csv_path = export_summary_table(summaries, results_dir, stem=f"{args.env}_summary")
    print(f"\nAblation complete! Plot: {out_plot} | Summary: {md_path}, {csv_path}")


if __name__ == "__main__":
    main()
