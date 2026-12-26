"""Generate a clean, publication-grade system architecture diagram for README.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def build_architecture_diagram(out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=240)
    fig.patch.set_facecolor("#0B1120")
    ax.set_facecolor("#0B1120")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Title
    ax.text(
        7.0,
        7.82,
        "Robot Arm RL & 3D Studio — System Architecture",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#F8FAFC",
    )
    ax.text(
        7.0,
        7.46,
        "Modular Goal-Conditioned RL, Sim-to-Real Physics Wrappers, Analytical IK Baseline & Ultra-HD WebGL Twin",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#94A3B8",
    )

    def panel(x, y, w, h, title, fill="#111827", border="#334155", title_color="#38BDF8"):
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=fill,
            edgecolor=border,
            linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + 0.18, y + h - 0.24, title, ha="left", va="center", fontsize=9.5, fontweight="bold", color=title_color)

    def node(cx, cy, w, h, title, sub, fill="#1E293B", border="#38BDF8", tcol="#F8FAFC", scol="#CBD5E1"):
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=fill,
            edgecolor=border,
            linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(cx, cy + h * 0.17, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tcol)
        ax.text(cx, cy - h * 0.20, sub, ha="center", va="center", fontsize=7.2, color=scol)

    def arrow(x1, y1, x2, y2, color="#64748B"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=1.6),
        )

    # Layer 1: Configuration & Orchestration (Top)
    panel(0.4, 5.95, 13.2, 1.2, "1. EXPERIMENT CONFIGURATION & CLI ORCHESTRATION", "#0F172A", "#1E3A8A", "#60A5FA")
    node(2.2, 6.42, 3.1, 0.68, "YAML Presets (configs/)", "Reach · Push · PickPlace · Slide · Vision", "#172554", "#3B82F6")
    node(5.55, 6.42, 3.0, 0.68, "Config Loader & Metadata", "Dataclass validation · config.yaml", "#172554", "#3B82F6")
    node(8.8, 6.42, 2.9, 0.68, "CLI & Ablation Drivers", "train.py · run_experiments.py", "#172554", "#3B82F6")
    node(12.0, 6.42, 2.8, 0.68, "Optuna Auto-Tuner", "tune.py · MedianPruner + SQLite", "#172554", "#3B82F6")

    # Layer 2: Simulation & Sim-to-Real Wrappers (Left-Center)
    panel(0.4, 2.95, 4.4, 2.75, "2. MUJOCO + GYM WRAPPERS", "#0F172A", "#0284C7", "#38BDF8")
    node(2.6, 5.02, 3.9, 0.62, "Gymnasium-Robotics Fetch (7-DoF)", "MuJoCo 4.1 physics · Dummy/SubprocVecEnv", "#132238", "#0EA5E9")
    node(2.6, 4.22, 3.9, 0.65, "Curriculum & Reward Shaping", "Spawn range ramp · Annealed dense reward", "#132238", "#0EA5E9")
    node(2.6, 3.42, 3.9, 0.68, "DR · Smoothing · Noise · Vision", "Mass/Friction/Damping · EMA · RGB 84x84", "#132238", "#0EA5E9")

    # Layer 3: Learning & Control Engines (Center)
    panel(5.05, 2.95, 4.2, 2.75, "3. POLICY & CONTROL ENGINES", "#0F172A", "#059669", "#34D399")
    node(7.15, 5.02, 3.75, 0.62, "Off-Policy Goal RL + HER", "TQC · SAC · TD3 · DDPG + HerReplayBuffer", "#062C24", "#10B981")
    node(7.15, 4.22, 3.75, 0.62, "Multi-Modal CNN + MLP & PPO", "MultiModalGoalExtractor · VecNormalize", "#062C24", "#10B981")
    node(7.15, 3.42, 3.75, 0.68, "Classical IK + FSM Baseline", "mj_jacSite Jacobian IK · Closed-loop FSM", "#2B1E08", "#F59E0B")

    # Layer 4: Evaluation & Stress Testing (Right)
    panel(9.5, 2.95, 4.1, 2.75, "4. EVALUATION & OOD SUITE", "#0F172A", "#7C3AED", "#C084FC")
    node(11.55, 5.02, 3.65, 0.62, "Policy Benchmarking", "Success Rate · Dist (cm) · Action Jerk", "#1F133A", "#8B5CF6")
    node(11.55, 4.22, 3.65, 0.65, "OOD Stress-Test Sweeps", "Obs Noise · Mass · Friction · Action Noise", "#1F133A", "#8B5CF6")
    node(11.55, 3.42, 3.65, 0.68, "Stats, HUD Video & PDF Report", "IQM + 95% Bootstrap CI · GIFs · ReportLab", "#1F133A", "#8B5CF6")

    # Layer 5: Artifacts & 3D Ultra-HD Studio (Bottom)
    panel(0.4, 0.35, 13.2, 2.32, "5. ARTIFACTS & ULTRA-HD 3D WEBGL ROBOTICS STUDIO (dashboard.py)", "#0F172A", "#0891B2", "#22D3EE")
    node(2.4, 1.80, 3.5, 0.68, "Saved Artifacts (runs/ & results/)", "Checkpoints (.zip) · evaluations.npz · Plots", "#0E2233", "#06B6D4")
    node(6.15, 1.80, 3.5, 0.68, "MuJoCo CAD & Rollout Server", "/api/scene · /api/rollout · /api/duel · Jobs", "#0E2233", "#06B6D4")
    node(10.8, 1.40, 5.2, 1.42, "Three.js WebGL2 Ultra-HD Studio\n(ACES Filmic PBR + UnrealBloomPass)", "Real CAD Robot Twin · Policy Duel Ghost Overlay\nCustom 3D Target · Live Job Studio & Charts", "#082F49", "#22D3EE")
    node(4.25, 0.88, 7.2, 0.65, "Automated Quality Verification (tests/ — 20 Pytest Unit & Integration Tests)", "Configs · Wrappers · Multimodal CNN · Jacobian IK · Training · Dashboard HTTP APIs", "#111C2D", "#475569")

    # Connecting Arrows
    arrow(2.6, 5.95, 2.6, 5.72, "#38BDF8")
    arrow(7.15, 5.95, 7.15, 5.72, "#34D399")
    arrow(11.55, 5.95, 11.55, 5.72, "#C084FC")
    arrow(4.82, 4.35, 5.05, 4.35, "#38BDF8")
    arrow(9.26, 4.35, 9.50, 4.35, "#34D399")
    arrow(2.4, 2.95, 2.4, 2.68, "#22D3EE")
    arrow(7.15, 2.95, 6.4, 2.68, "#22D3EE")
    arrow(11.55, 2.95, 11.2, 2.68, "#22D3EE")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = build_architecture_diagram(Path("results/architecture_diagram.png"))
    print(f"Saved {p}")
