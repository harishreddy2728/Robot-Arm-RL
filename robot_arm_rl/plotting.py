"""Publication-grade statistical aggregation and plotting for Fetch RL experiments."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def interquartile_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Compute Interquartile Mean (IQM) across runs along ``axis`` (RLiable-style)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[axis] < 4:
        return np.mean(arr, axis=axis)
    sorted_arr = np.sort(arr, axis=axis)
    n = arr.shape[axis]
    low = int(np.floor(0.25 * n))
    high = int(np.ceil(0.75 * n))
    slc = [slice(None)] * arr.ndim
    slc[axis] = slice(low, high)
    return np.mean(sorted_arr[tuple(slc)], axis=axis)


def bootstrap_ci(
    mat: np.ndarray,
    stat_fn=np.mean,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute central statistic and stratified bootstrap confidence intervals.

    Args:
        mat: Shape ``(n_seeds, n_steps)``.
    Returns:
        ``(center, lower_bound, upper_bound)`` each of shape ``(n_steps,)``.
    """
    mat = np.asarray(mat, dtype=np.float64)
    center = stat_fn(mat, axis=0)
    n_seeds = mat.shape[0]
    if n_seeds <= 1:
        return center, center, center

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seeds, size=(n_bootstrap, n_seeds))
    samples = stat_fn(mat[idx], axis=1)  # (n_bootstrap, n_steps)
    alpha = (1.0 - ci) / 2.0
    low = np.quantile(samples, alpha, axis=0)
    high = np.quantile(samples, 1.0 - alpha, axis=0)
    return center, low, high


def load_variant_curves(variant_dir: Path) -> list[dict[str, Any]]:
    """Load evaluations.npz across all ``seed*`` subdirectories."""
    curves = []
    for seed_dir in sorted(variant_dir.glob("seed*")):
        eval_file = seed_dir / "evaluations.npz"
        if not eval_file.exists():
            continue
        data = np.load(eval_file)
        if "successes" not in data:
            continue
        steps = data["timesteps"]
        succ = data["successes"].mean(axis=1)
        rets = data["results"].mean(axis=1) if "results" in data else None
        ep_lens = data["ep_lengths"].mean(axis=1) if "ep_lengths" in data else None
        curves.append(
            {
                "seed": seed_dir.name,
                "timesteps": steps,
                "success_rate": succ,
                "mean_return": rets,
                "ep_length": ep_lens,
            }
        )
    return curves


def summarize_variants(env_dir: Path) -> list[dict[str, Any]]:
    """Aggregate final & best metrics across seeds for every variant in ``env_dir``."""
    summaries = []
    for variant_dir in sorted(p for p in env_dir.iterdir() if p.is_dir()):
        curves = load_variant_curves(variant_dir)
        if not curves:
            continue
        n = min(len(c["success_rate"]) for c in curves)
        steps = curves[0]["timesteps"][:n]
        succ_mat = np.stack([c["success_rate"][:n] for c in curves])
        final_succ = succ_mat[:, -1]
        best_succ = succ_mat.max(axis=1)

        # Steps to 80% success threshold (if reached by mean curve)
        mean_curve = succ_mat.mean(axis=0)
        reached = np.where(mean_curve >= 0.80)[0]
        steps_to_80 = int(steps[reached[0]]) if len(reached) > 0 else None

        summaries.append(
            {
                "variant": variant_dir.name,
                "n_seeds": len(curves),
                "max_steps": int(steps[-1]),
                "final_success_mean": float(final_succ.mean()),
                "final_success_std": float(final_succ.std()),
                "final_success_iqm": float(interquartile_mean(final_succ)),
                "best_success_mean": float(best_succ.mean()),
                "best_success_std": float(best_succ.std()),
                "steps_to_80pct": steps_to_80,
                "timesteps": steps,
                "succ_mat": succ_mat,
            }
        )
    return summaries


def plot_learning_curves(
    env_dir: Path,
    out_path: Path,
    title: str | None = None,
    stat: str = "mean",
    ci_mode: str = "bootstrap",
    baselines: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Generate a two-panel learning curve + final performance comparison figure."""
    summaries = summarize_variants(env_dir)
    if not summaries:
        raise ValueError(f"No evaluation curves found in {env_dir}")

    stat_fn = interquartile_mean if stat == "iqm" else np.mean

    fig, (ax_curve, ax_bar) = plt.subplots(
        1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    bar_labels, bar_means, bar_stds, bar_colors = [], [], [], []

    for idx, s in enumerate(summaries):
        color = colors[idx % len(colors)]
        steps = s["timesteps"]
        mat = s["succ_mat"]

        if ci_mode == "bootstrap":
            center, low, high = bootstrap_ci(mat, stat_fn=stat_fn)
        else:
            center = stat_fn(mat, axis=0)
            std = mat.std(axis=0)
            low, high = np.clip(center - std, 0.0, 1.0), np.clip(center + std, 0.0, 1.0)

        label = f"{s['variant']} (n={s['n_seeds']})"
        ax_curve.plot(steps, center, label=label, color=color, linewidth=2.0)
        ax_curve.fill_between(steps, low, high, color=color, alpha=0.18)

        bar_labels.append(s["variant"])
        bar_means.append(s["final_success_mean"])
        bar_stds.append(s["final_success_std"])
        bar_colors.append(color)

    if baselines:
        for b_name, b_val in baselines.items():
            ax_curve.axhline(
                b_val,
                linestyle="--",
                linewidth=1.5,
                alpha=0.8,
                label=f"{b_name} ({b_val:.0%})",
            )

    ax_curve.set_xlabel("Training steps")
    ax_curve.set_ylabel("Evaluation success rate")
    ax_curve.set_title(title or f"{env_dir.name} Learning Curves ({stat.upper()}, {ci_mode})")
    ax_curve.set_ylim(-0.03, 1.03)
    ax_curve.grid(alpha=0.3)
    ax_curve.legend(loc="lower right", fontsize=8.5)

    x_pos = np.arange(len(bar_labels))
    ax_bar.bar(x_pos, bar_means, yerr=bar_stds, capsize=4, color=bar_colors, alpha=0.85)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(bar_labels, rotation=25, ha="right", fontsize=8.5)
    ax_bar.set_ylim(0.0, 1.08)
    ax_bar.set_ylabel("Final success rate")
    ax_bar.set_title("Final Performance")
    ax_bar.grid(axis="y", alpha=0.3)

    for x, m in zip(x_pos, bar_means):
        ax_bar.text(x, min(m + 0.03, 1.02), f"{m:.0%}", ha="center", va="bottom", fontsize=8.5)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summaries


def export_summary_table(summaries: list[dict[str, Any]], out_dir: Path, stem: str = "summary") -> tuple[Path, Path]:
    """Write Markdown and CSV summary tables from ``summarize_variants`` output."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"

    fields = [
        "variant",
        "n_seeds",
        "max_steps",
        "final_success_mean",
        "final_success_std",
        "final_success_iqm",
        "best_success_mean",
        "best_success_std",
        "steps_to_80pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({k: row[k] for k in fields})

    lines = [
        "| Variant | Seeds | Final Success | IQM | Best Success | Steps to 80% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        s80 = f"{s['steps_to_80pct']:,}" if s["steps_to_80pct"] is not None else "—"
        lines.append(
            f"| `{s['variant']}` | {s['n_seeds']} | "
            f"{s['final_success_mean']:.1%} +/- {s['final_success_std']:.1%} | "
            f"{s['final_success_iqm']:.1%} | "
            f"{s['best_success_mean']:.1%} +/- {s['best_success_std']:.1%} | "
            f"{s80} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, csv_path


def plot_robustness_report(report_json: Path, out_path: Path) -> Path:
    """Plot success-rate degradation curves across perturbation sweeps."""
    data = json.loads(Path(report_json).read_text(encoding="utf-8"))
    sweeps = data.get("sweeps", {})
    if not sweeps:
        raise ValueError(f"No sweeps found in {report_json}")

    n_panels = len(sweeps)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.2), squeeze=False)
    for ax, (sweep_name, entries) in zip(axes[0], sweeps.items()):
        xs = [e["level"] for e in entries]
        ys = [e["success_rate"] for e in entries]
        ax.plot(xs, ys, marker="o", linewidth=2.0)
        ax.set_title(sweep_name.replace("_", " ").title())
        ax.set_xlabel("Perturbation level")
        ax.set_ylabel("Success rate")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Robustness Profile: {data.get('env_id', '')} ({data.get('policy_label', '')})")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
