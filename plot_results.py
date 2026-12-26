"""Plot multi-seed learning curves (IQM/mean + bootstrap CI/std) and export summary tables.

Examples
--------
python plot_results.py --env FetchPickAndPlace-v4 --out results/pickplace.png
python plot_results.py --env FetchPush-v4 --stat iqm --ci bootstrap --ik-baseline 0.95
"""
from __future__ import annotations

import argparse
from pathlib import Path

from robot_arm_rl.plotting import export_summary_table, plot_learning_curves, plot_robustness_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate and plot Fetch RL experiments.")
    p.add_argument("--env", default="FetchReach-v4")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/learning_curves.png")
    p.add_argument("--stat", choices=["mean", "iqm"], default="mean")
    p.add_argument("--ci", choices=["bootstrap", "std"], default="bootstrap")
    p.add_argument("--summary-dir", default=None, help="Directory for summary.md and summary.csv")
    p.add_argument("--ik-baseline", type=float, default=None, help="Optional IK baseline success rate [0,1]")
    p.add_argument("--robustness-json", default=None, help="Optional robustness JSON to plot instead")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.robustness_json is not None:
        out = plot_robustness_report(Path(args.robustness_json), Path(args.out))
        print(f"Saved {out}")
        return

    env_dir = Path(args.runs) / args.env
    if not env_dir.exists():
        raise SystemExit(f"No runs found in {env_dir}")

    baselines = {"IK Baseline": args.ik_baseline} if args.ik_baseline is not None else None
    try:
        summaries = plot_learning_curves(
            env_dir=env_dir,
            out_path=Path(args.out),
            stat=args.stat,
            ci_mode=args.ci,
            baselines=baselines,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    summary_dir = Path(args.summary_dir) if args.summary_dir else Path(args.out).parent
    md_path, csv_path = export_summary_table(summaries, summary_dir, stem=f"{args.env}_summary")
    print(f"Saved {args.out}")
    print(f"Saved {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
