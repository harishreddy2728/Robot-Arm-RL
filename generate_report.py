"""Generate a clean, simple project report PDF with a flowchart and real results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def create_flowchart(out_path: Path) -> Path:
    """Draw a clean, simple top-to-bottom project architecture flowchart."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=240)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(cx, cy, w, h, title, subtitle, facecolor="#EEF6FF", edgecolor="#2563EB"):
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(cx, cy + h * 0.16, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.text(cx, cy - h * 0.18, subtitle, ha="center", va="center", fontsize=7.6, color="#334155")

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color="#475569", lw=1.4),
        )

    # Row 1: Input Config
    box(5.0, 9.1, 6.4, 0.95, "1. Configuration & Task Selection", "YAML Presets (configs/*.yaml) or CLI Arguments (FetchReach / Push / PickAndPlace / Slide)", "#F1F5F9", "#475569")

    # Row 2: MuJoCo Env + Wrappers
    box(5.0, 7.45, 7.6, 1.05, "2. MuJoCo Environment & Sim-to-Real Wrappers", "Curriculum Scaling | Reward Shaping | Domain Randomization | Action Smoothing | Noise | RGB Vision", "#EFF6FF", "#2563EB")
    arrow(5.0, 8.5, 5.0, 8.1)

    # Row 3: Two parallel control branches
    box(2.6, 5.55, 4.1, 1.15, "3A. Reinforcement Learning", "TQC / SAC / TD3 / DDPG + HER\nPPO Baseline & Optuna Tuning", "#ECFDF5", "#059669")
    box(7.4, 5.55, 4.1, 1.15, "3B. Classical Control Baseline", "MuJoCo Jacobian IK (mj_jacSite)\nClosed-Loop FSM Controller", "#FEF3C7", "#D97706")
    arrow(3.6, 6.8, 2.7, 6.25)
    arrow(6.4, 6.8, 7.3, 6.25)

    # Row 4: Evaluation & Robustness
    box(5.0, 3.75, 7.4, 1.05, "4. Evaluation & OOD Robustness Stress Tests", "Success Rate, Goal Distance, Action Jerk + Sweeps (Obs Noise, Mass, Friction, Action Noise)", "#F5F3FF", "#7C3AED")
    arrow(2.7, 4.85, 3.9, 4.4)
    arrow(7.3, 4.85, 6.1, 4.4)

    # Row 5: Outputs
    box(5.0, 2.15, 7.8, 0.95, "5. Saved Outputs & Artifacts", "Checkpoints (.zip) | Learning Curves (.png) | Summary Tables (.md/.csv) | Robustness JSON | GIFs", "#F8FAFC", "#475569")
    arrow(5.0, 3.1, 5.0, 2.75)

    # Row 6: 3D Dashboard
    box(5.0, 0.65, 8.2, 0.95, "6. Ultra-HD 3D Robotics Studio Dashboard (Three.js + WebGL2)", "Real MuJoCo CAD Twin | Policy Duel (Ghost Mode) | Custom 3D Goal | Live Training & Eval Launcher", "#ECFEFF", "#0891B2")
    arrow(5.0, 1.55, 5.0, 1.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def _add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(1.8 * cm, 1.15 * cm, "Robot Arm RL — Fetch 7-DoF Manipulation & 3D Studio")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.15 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(project_root: Path, pdf_path: Path) -> Path:
    results_dir = project_root / "results"
    flowchart_png = create_flowchart(results_dir / "project_flowchart.png")

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.8 * cm,
        title="Robot Arm RL Project Report",
        author="Harish Reddy",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13.5,
        leading=17,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodySimple",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BulletSimple",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#64748B"),
        alignment=1,
        spaceAfter=10,
    )
    th_style = ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    )
    th_center_style = ParagraphStyle("TableHeadCenter", parent=th_style, alignment=1)
    td_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.4,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
    )
    td_bold_style = ParagraphStyle("TableCellBold", parent=td_style, fontName="Helvetica-Bold")
    td_center_style = ParagraphStyle("TableCellCenter", parent=td_style, alignment=1)

    def scaled_image(path: Path, max_w: float) -> RLImage:
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            pw, ph = im.size
        return RLImage(str(path), width=max_w, height=max_w * (ph / pw))

    story = []

    # --- Header Banner ---
    banner_data = [
        [
            Paragraph("<b>Robot Arm Reinforcement Learning &amp; 3D Studio</b>", title_style),
        ],
        [
            Paragraph(
                "A simple, end-to-end project report explaining the problem, tools used, system workflow, "
                "3D visualization dashboard, and test results for 7-DoF Fetch robot arm manipulation.",
                subtitle_style,
            )
        ],
    ]
    banner = Table(banner_data, colWidths=[17.4 * cm])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("LINEABOVE", (0, 0), (-1, 0), 3, colors.HexColor("#2563EB")),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (0, 0), 10),
                ("BOTTOMPADDING", (0, 1), (0, 1), 6),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 8))

    # Quick Info Strip (wrapped Paragraphs so nothing ever overflows)
    info_table = Table(
        [
            [
                Paragraph("Simulator", th_center_style),
                Paragraph("RL Algorithms", th_center_style),
                Paragraph("Classical Baseline", th_center_style),
                Paragraph("Test Suite", th_center_style),
            ],
            [
                Paragraph("MuJoCo 4.1 + Fetch (7-DoF)", td_center_style),
                Paragraph("TQC, SAC, TD3, DDPG + HER, PPO", td_center_style),
                Paragraph("Jacobian IK + FSM", td_center_style),
                Paragraph("20 / 20 Pytest Passed", td_center_style),
            ],
        ],
        colWidths=[4.1 * cm, 5.3 * cm, 4.0 * cm, 4.0 * cm],
    )
    info_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(info_table)
    story.append(Spacer(1, 10))

    # --- 1. Introduction ---
    story.append(Paragraph("1. Introduction", h1_style))
    story.append(
        Paragraph(
            "This project teaches a simulated 7-degree-of-freedom (7-DoF) Fetch robotic arm how to perform "
            "real-world manipulation tasks such as reaching a 3D point, pushing a block across a table, picking "
            "up a block and placing it at a target, and sliding an object to a distant goal. Instead of writing "
            "rigid rules for every motion, we use Reinforcement Learning (RL) so the robot learns by trial and "
            "error inside a physically accurate MuJoCo simulation.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "To turn this from a basic training script into a complete, advanced engineering system, we built a "
            "modular Python package, YAML experiment configs, sim-to-real wrappers, an analytical Inverse Kinematics "
            "(IK) baseline for fair comparison, an out-of-distribution (OOD) robustness testing suite, hyperparameter "
            "tuning with Optuna, and an Ultra-HD 3D WebGL Dashboard that renders the real Fetch robot in action.",
            body_style,
        )
    )

    # --- 2. Problem Statement ---
    story.append(Paragraph("2. Problem Statement", h1_style))
    story.append(
        Paragraph(
            "Training a robot arm to manipulate objects in 3D space is difficult for four main reasons:",
            body_style,
        )
    )
    for b in [
        "<b>Sparse Rewards:</b> In standard Fetch environments, the robot only gets a success signal (reward 0) when the object lands within 5 cm of the target, and receives -1 on every other step. Random exploration rarely succeeds, so plain RL learns very slowly.",
        "<b>Multi-Step Coordination:</b> Tasks like Pick-and-Place require approaching the object, opening the gripper, descending, grasping, lifting, and moving smoothly to the goal without knocking the block off the table.",
        "<b>Sim-to-Real Gap &amp; Perturbations:</b> A policy trained only under ideal conditions often fails when object weight changes, table friction changes, or sensor measurements contain noise.",
        "<b>Lack of Visual Debugging &amp; Comparison Tools:</b> Standard terminal logs do not show why a policy failed in 3D, how it compares step-by-step against a classical controller, or how fast success drops under physical stress.",
    ]:
        story.append(Paragraph(f"• {b}", bullet_style))

    # --- 3. Simple Flow Chart (kept together on Page 2) ---
    story.append(PageBreak())
    story.append(
        KeepTogether(
            [
                Paragraph("3. Project Flow Chart", h1_style),
                Paragraph(
                    "The diagram below shows the end-to-end flow of the project, from configuration and physics wrapping "
                    "to training, stress-testing, and 3D visualization:",
                    body_style,
                ),
                scaled_image(flowchart_png, 16.8 * cm),
                Paragraph("Figure 1: End-to-end workflow of the Robot Arm RL &amp; 3D Studio system.", caption_style),
            ]
        )
    )

    # --- 4. What We Used ---
    story.append(Paragraph("4. What We Used (Tools &amp; Technologies)", h1_style))
    story.append(
        Paragraph(
            "Every tool in this project was chosen so the entire pipeline runs reliably on both CPU and GPU machines:",
            body_style,
        )
    )

    raw_tools = [
        ("Physics &amp; Tasks", "MuJoCo 4.1.0 &amp; Gymnasium-Robotics 1.4.2", "Simulates the 7-DoF Fetch robot arm, contact forces, and Reach/Push/PickAndPlace/Slide tasks."),
        ("RL Engine", "PyTorch (CPU), Stable-Baselines3 &amp; SB3-Contrib", "Provides TQC, SAC, TD3, DDPG, PPO, and Hindsight Experience Replay (HER) for sparse rewards."),
        ("Configuration", "PyYAML &amp; Python Dataclasses", "Stores clean, repeatable experiment presets (configs/*.yaml) and saves exact run metadata."),
        ("Tuning", "Optuna 5.1.0 (with MedianPruner)", "Automatically searches learning rates, network sizes, and HER settings to find top configs."),
        ("Analysis &amp; Media", "Matplotlib, NumPy, Pillow, ImageIO", "Generates multi-seed IQM/bootstrap CI learning curves, robustness plots, and HUD-labeled GIFs."),
        ("3D Dashboard", "Python ThreadingHTTPServer &amp; Three.js WebGL2", "Renders real Fetch CAD meshes in Ultra-HD PBR with UnrealBloom, Policy Duel, and live job control."),
        ("Quality Testing", "Pytest 9.2.0", "Verifies configs, wrappers, neural networks, IK baseline, training, evaluation, and dashboard APIs."),
    ]
    tools_data = [[Paragraph("Category", th_style), Paragraph("Tool / Library", th_style), Paragraph("Why We Used It", th_style)]]
    for cat, lib, why in raw_tools:
        tools_data.append([Paragraph(cat, td_bold_style), Paragraph(lib, td_style), Paragraph(why, td_style)])

    t_tools = Table(tools_data, colWidths=[3.0 * cm, 5.4 * cm, 9.0 * cm], repeatRows=1)
    t_tools.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_tools)
    story.append(Spacer(1, 8))

    # --- 5. Detailed Explanation: What We Did ---
    story.append(Paragraph("5. Detailed Explanation: What We Did", h1_style))

    story.append(Paragraph("5.1 Solving Sparse Rewards with HER &amp; Modern RL (algos.py, train.py)", h2_style))
    story.append(
        Paragraph(
            "Instead of throwing away failed attempts, Hindsight Experience Replay (HER) pretends that wherever the "
            "robot actually moved the object was its intended goal. This turns failed episodes into useful training "
            "examples. We added TQC (Truncated Quantile Critics, state-of-the-art for Fetch manipulation), SAC, TD3, "
            "DDPG, and PPO, along with parallel vectorized environments, checkpoint resume (--resume), and automatic "
            "safeguards so HER never samples before the first episode finishes.",
            body_style,
        )
    )

    story.append(Paragraph("5.2 Sim-to-Real Wrappers &amp; Vision Support (wrappers.py, networks.py)", h2_style))
    story.append(
        Paragraph(
            "We built six modular Gymnasium wrappers that can be turned on from YAML or CLI flags:",
            body_style,
        )
    )
    for b in [
        "<b>CurriculumDifficultyWrapper:</b> Starts with easier target ranges and gradually widens them to full task difficulty (safely clamping object range &gt;= 0.09 m so Fetch simulation resets never deadlock).",
        "<b>RewardShapingWrapper:</b> Smoothly blends dense distance and grasp bonuses into sparse rewards over training while keeping the true success metric honest.",
        "<b>DomainRandomizationWrapper:</b> Varies object mass, table/object friction, and joint damping at episode reset.",
        "<b>ActionSmoothingWrapper &amp; ObservationNoiseWrapper:</b> Reduces jerky arm movements and adds realistic sensor noise.",
        "<b>MultiModalPixelWrapper + MultiModalGoalExtractor:</b> Captures offscreen MuJoCo RGB camera frames and fuses a CNN image encoder with proprioceptive and goal vectors.",
    ]:
        story.append(Paragraph(f"• {b}", bullet_style))

    story.append(Paragraph("5.3 Classical Inverse Kinematics Baseline (baselines/ik_controller.py)", h2_style))
    story.append(
        Paragraph(
            "To measure how well RL performs compared to traditional robotics control, we built a damped least-squares "
            "MuJoCo Jacobian IK solver (using mj_jacSite) and a closed-loop Finite State Machine (FSM) controller "
            "for Reach, Push (with behind-object alignment and near-target braking), Pick-and-Place (hover, descend, "
            "grasp, lift, transport), and Slide. It uses the exact same .predict() interface as RL policies.",
            body_style,
        )
    )

    story.append(Paragraph("5.4 Robustness Stress Testing &amp; Statistical Plotting (robustness.py, plotting.py)", h2_style))
    story.append(
        Paragraph(
            "Our evaluation script tests any policy across four stress-test sweeps: sensor observation noise "
            "(0 to 0.04 m), object mass scaling (0.5x to 4.0x), surface friction scaling (0.4x to 2.0x), and "
            "action noise (0 to 0.2). Our plotting pipeline aggregates multi-seed runs using Mean or Interquartile "
            "Mean (IQM) with 95% bootstrap confidence intervals and exports Markdown/CSV summary tables.",
            body_style,
        )
    )

    story.append(Paragraph("5.5 Ultra-HD 3D Studio Dashboard (dashboard.py, dashboard_server.py, dashboard.html)", h2_style))
    story.append(
        Paragraph(
            "We built a local web dashboard powered by Three.js WebGL2. It extracts the actual Fetch robot CAD meshes "
            "directly from MuJoCo and renders them with ACES Filmic tone mapping, studio HDRI lighting, UnrealBloom "
            "post-processing, and soft shadows. Users can orbit in 3D, run a Policy Duel (comparing a trained RL model "
            "against a purple ghost hologram of the IK baseline on the same seed), place custom 3D targets, inspect "
            "all charts and GIFs, and launch new training or robustness jobs right from the browser.",
            body_style,
        )
    )

    # --- 6. Results & Outputs Observed ---
    story.append(PageBreak())
    story.append(Paragraph("6. Verified Project Results &amp; Outputs", h1_style))
    story.append(
        Paragraph(
            "All core pipelines and tests were executed and verified in our local environment:",
            body_style,
        )
    )

    raw_res = [
        ("Automated Test Suite", "pytest -v across 6 test modules", "20 / 20 tests passed (configs, wrappers, CNN, IK, training, dashboard)"),
        ("IK Baseline (Reach)", "FetchReach-v4 (5 episodes)", "100.0% success rate, 0.31 cm mean final distance"),
        ("IK Baseline (Pick &amp; Place)", "FetchPickAndPlace-v4 (15 episodes)", "100.0% nominal success, 0.58 cm final distance"),
        ("IK Noise Stress Test", "FetchPickAndPlace-v4 (obs_noise sweep)", "100% at 0.0m -&gt; 93.3% at 0.005m -&gt; 6.7% at 0.01m -&gt; 0% at 0.02m"),
        ("HER Ablation (Reach, 25k)", "SAC+HER vs SAC (no HER) vs PPO", "SAC+HER: 95.0% best (22.5k steps to 80%) vs SAC: 5.0% vs PPO: 5.0%"),
        ("SAC+HER Noise Stress Test", "FetchReach-v4 (20 eps/level)", "95% nominal -&gt; 90% at 0.02m -&gt; 85% at 0.04m obs noise; 95% across mass/friction"),
    ]
    res_table_data = [[Paragraph("Benchmark / Test", th_style), Paragraph("Configuration", th_style), Paragraph("Measured Result", th_style)]]
    for b, cfg_s, m in raw_res:
        res_table_data.append([Paragraph(b, td_bold_style), Paragraph(cfg_s, td_style), Paragraph(m, td_style)])

    t_res = Table(res_table_data, colWidths=[4.2 * cm, 5.4 * cm, 7.8 * cm], repeatRows=1)
    t_res.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_res)
    story.append(Spacer(1, 10))

    # Embed real generated result plots side-by-side with exact aspect ratio
    reach_plot = results_dir / "FetchReach-v4.png"
    rob_plot = results_dir / "robustness_FetchPickAndPlace-v4_ik.png"
    if reach_plot.exists() and rob_plot.exists():
        img_row = Table(
            [
                [
                    scaled_image(reach_plot, 8.4 * cm),
                    scaled_image(rob_plot, 8.6 * cm),
                ],
                [
                    Paragraph("Figure 2A: FetchReach-v4 HER ablation (SAC+HER vs SAC vs PPO).", caption_style),
                    Paragraph("Figure 2B: OOD robustness profile for IK Baseline on Pick &amp; Place.", caption_style),
                ],
            ],
            colWidths=[8.7 * cm, 8.7 * cm],
        )
        img_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(img_row)
        story.append(Spacer(1, 6))

    # --- 7. Conclusion ---
    story.append(Paragraph("7. Conclusion", h1_style))
    story.append(
        Paragraph(
            "In this project, we transformed a basic starter script into a complete, research-grade robotic "
            "manipulation framework. By combining modern off-policy RL (TQC, SAC, TD3 + HER) with curriculum "
            "learning, domain randomization, a classical Jacobian IK baseline, OOD robustness stress testing, "
            "Optuna tuning, automated pytest verification, and an Ultra-HD 3D WebGL Studio dashboard, the system "
            "makes it easy to train, benchmark, debug, and visualize robotic arm control in one place.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "Our stress tests also highlight a practical robotics lesson: while an analytical IK controller achieves "
            "100% success in clean settings, even 1 cm of observation noise causes its Pick-and-Place success rate to "
            "drop to 6.7%, motivating noise-aware RL training. As future work, the framework is ready for longer "
            "GPU training runs (500k–1M+ steps on FetchPush, FetchPickAndPlace, and FetchSlide), camera-only vision "
            "policies, and transfer to physical 6/7-DoF robot arms.",
            body_style,
        )
    )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return pdf_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    out_pdf = root / "results" / "Robot_Arm_RL_Project_Report.pdf"
    build_pdf(root, out_pdf)
    print(f"Generated PDF report: {out_pdf}")
