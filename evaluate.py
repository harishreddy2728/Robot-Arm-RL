"""Evaluate a trained RL policy or analytical IK baseline, including OOD robustness sweeps.

Examples
--------
# Standard RL policy evaluation + HUD-annotated GIF
python evaluate.py --model runs/FetchReach-v4/sac_her/seed0/best_model.zip \
    --env FetchReach-v4 --algo sac --episodes 50 --record results/reach.gif

# Classical Jacobian/FSM IK baseline comparison
python evaluate.py --baseline ik --env FetchPickAndPlace-v4 --episodes 50

# Full robustness sweep (obs noise, mass, friction, action noise) + plot
python evaluate.py --model runs/FetchPush-v4/sac_her/seed0/best_model.zip \
    --env FetchPush-v4 --algo sac --robustness --out-json results/robustness_push.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

from robot_arm_rl.algos import ALGOS, load_model
from robot_arm_rl.baselines import FetchIKController
from robot_arm_rl.plotting import plot_robustness_report
from robot_arm_rl.robustness import evaluate_policy, run_robustness_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Fetch RL policies or IK baseline.")
    p.add_argument("--model", default=None, help="Path to trained SB3 .zip model")
    p.add_argument("--baseline", choices=["ik"], default=None, help="Use analytical baseline instead of --model")
    p.add_argument("--env", default="FetchReach-v4")
    p.add_argument("--algo", choices=sorted(ALGOS.keys()), default="sac")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--obs-noise", type=float, default=0.0)
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--mass-scale", type=float, default=1.0)
    p.add_argument("--friction-scale", type=float, default=1.0)
    p.add_argument("--damping-scale", type=float, default=1.0)
    p.add_argument("--use-images", action="store_true")
    p.add_argument("--image-size", type=int, default=84)
    p.add_argument("--record", default=None, help="Output .gif or .mp4 (records first 3 episodes)")
    p.add_argument("--render", action="store_true", help="Open live MuJoCo viewer")
    p.add_argument("--robustness", action="store_true", help="Run full OOD robustness sweep")
    p.add_argument("--out-json", default=None, help="Save robustness JSON report")
    p.add_argument("--plot-out", default=None, help="Optional robustness PNG plot path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.baseline is None and args.model is None:
        raise SystemExit("Provide either --model <path.zip> or --baseline ik.")

    if args.baseline == "ik":
        policy = FetchIKController(env_id=args.env)
        policy_label = "IK-Baseline"
    else:
        policy = load_model(
            args.model,
            algo_name=args.algo,
            env_id=args.env,
            use_images=args.use_images,
            image_size=args.image_size,
        )
        policy_label = f"{args.algo.upper()}"

    if args.robustness:
        out_json = args.out_json or f"results/robustness_{args.env}_{policy_label.lower()}.json"
        report = run_robustness_suite(
            policy=policy,
            env_id=args.env,
            policy_label=policy_label,
            episodes=args.episodes,
            seed=args.seed,
            use_images=args.use_images,
            image_size=args.image_size,
            out_json=out_json,
        )
        nom = report["nominal"]
        print(f"Nominal ({policy_label} on {args.env}): {nom['success_rate']:.1%} success, return {nom['mean_return']:.2f}")
        for sweep_name, entries in report["sweeps"].items():
            summary_str = ", ".join(f"{e['level']}: {e['success_rate']:.0%}" for e in entries)
            print(f"  {sweep_name}: {summary_str}")
        print(f"Saved report to {out_json}")

        plot_out = args.plot_out or str(Path(out_json).with_suffix(".png"))
        plot_robustness_report(Path(out_json), Path(plot_out))
        print(f"Saved robustness plot to {plot_out}")
        return

    metrics = evaluate_policy(
        policy=policy,
        env_id=args.env,
        episodes=args.episodes,
        seed=args.seed,
        obs_noise_std=args.obs_noise,
        action_noise_std=args.action_noise,
        mass_scale=args.mass_scale,
        friction_scale=args.friction_scale,
        damping_scale=args.damping_scale,
        use_images=args.use_images,
        image_size=args.image_size,
        record_path=args.record,
        render=args.render,
        policy_label=policy_label,
    )
    print(f"Policy:       {policy_label} on {args.env}")
    print(f"Episodes:     {metrics['episodes']}")
    print(f"Success rate: {metrics['success_rate']:.1%}")
    print(f"Mean return:  {metrics['mean_return']:.2f} +/- {metrics['std_return']:.2f}")
    print(f"Mean length:  {metrics['mean_ep_length']:.1f} steps")
    print(f"Final dist:   {metrics['mean_final_goal_dist'] * 100:.2f} cm")
    print(f"Action jerk:  {metrics['mean_action_jerk']:.4f}")
    if args.record:
        print(f"Saved video to {args.record}")


if __name__ == "__main__":
    main()
