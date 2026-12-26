"""End-to-end smoke tests for training, checkpointing, evaluation, robustness, and plotting."""
import json
from pathlib import Path

from robot_arm_rl.algos import load_model
from robot_arm_rl.config import load_config
from robot_arm_rl.plotting import export_summary_table, plot_learning_curves, plot_robustness_report
from robot_arm_rl.robustness import evaluate_policy, run_robustness_suite
from train import run_training


def test_end_to_end_tqc_her_train_eval_plot(tmp_path: Path):
    cfg = load_config(
        overrides={
            "env": {"env_id": "FetchReach-v4", "n_envs": 2},
            "algo": {
                "name": "tqc",
                "learning_starts": 120,
                "batch_size": 32,
                "buffer_size": 1000,
                "net_arch": [64, 64],
            },
            "her": {"enabled": True, "n_sampled_goal": 2},
            "wrappers": {
                "curriculum": True,
                "domain_randomization": True,
                "reward_shaping_weight": 0.25,
                "action_smoothing": 0.1,
            },
            "train": {
                "total_timesteps": 300,
                "seed": 0,
                "eval_freq": 150,
                "eval_episodes": 4,
                "checkpoint_freq": 300,
                "out_dir": str(tmp_path / "runs"),
            },
        }
    )
    run_dir = run_training(cfg, progress_bar=False)
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "evaluations.npz").exists()
    assert (run_dir / "final_model.zip").exists()

    model = load_model(run_dir / "final_model.zip", algo_name="tqc", env_id="FetchReach-v4")
    metrics = evaluate_policy(model, env_id="FetchReach-v4", episodes=3, seed=10)
    assert 0.0 <= metrics["success_rate"] <= 1.0

    # Plotting + summary export
    env_dir = tmp_path / "runs" / "FetchReach-v4"
    plot_path = tmp_path / "results" / "curves.png"
    summaries = plot_learning_curves(env_dir, plot_path, stat="iqm", ci_mode="bootstrap")
    md_path, csv_path = export_summary_table(summaries, tmp_path / "results")
    assert plot_path.exists()
    assert md_path.exists()
    assert csv_path.exists()


def test_robustness_suite_and_plot(tmp_path: Path):
    from robot_arm_rl.baselines import FetchIKController

    report_json = tmp_path / "robustness.json"
    report = run_robustness_suite(
        policy=FetchIKController("FetchReach-v4"),
        env_id="FetchReach-v4",
        policy_label="IK-Baseline",
        episodes=3,
        seed=0,
        out_json=report_json,
    )
    assert report_json.exists()
    loaded = json.loads(report_json.read_text(encoding="utf-8"))
    assert "obs_noise_std" in loaded["sweeps"]
    assert "mass_scale" in loaded["sweeps"]
    assert report["nominal"]["success_rate"] >= 0.6

    rob_png = tmp_path / "robustness.png"
    plot_robustness_report(report_json, rob_png)
    assert rob_png.exists()
