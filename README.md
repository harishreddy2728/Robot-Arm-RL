# Robot Arm RL: Fetch Manipulation Suite & 3D Studio

Reinforcement learning, classical control, OOD robustness benchmarking, and an **Ultra-HD 3D WebGL Studio** for a simulated 7-DoF Fetch robot arm using **MuJoCo**, **Gymnasium-Robotics**, **Stable-Baselines3**, **SB3-Contrib**, and **Three.js**.

The repository compares off-policy goal-conditioned RL (**TQC**, **SAC**, **TD3**, **DDPG** + **Hindsight Experience Replay**), **PPO**, multimodal **CNN + state** policies, curriculum & domain-randomized sim-to-real training, and an analytical **MuJoCo Jacobian IK / FSM controller baseline**.

![Fetch Pick-and-Place Analytical IK Demo](results/ik_pickplace.gif)

## Architecture Flow Chart

![Project Flow Chart](results/project_flowchart.png)

## Key Capabilities

- **3D Ultra-HD Robotics Studio Dashboard (`dashboard.py`, `robot_arm_rl/dashboard_server.py`, `robot_arm_rl/static/dashboard.html`)**:
  - Real-time Three.js WebGL2 digital twin built directly from the Fetch robot's MuJoCo CAD meshes (`robot0:base_link`, torso, head, 7-DoF arm links, articulated gripper fingers, table, and object cube).
  - **Ultra-HD PBR Post-Processing**: `ACESFilmicToneMapping`, `PCFSoftShadowMap` (2048×2048), studio HDRI (`RoomEnvironment`), procedural micro-roughness textures, `EffectComposer` + `UnrealBloomPass` + `OutputPass`, selectable **HD (1x) / Ultra-HD (2x) / 4K Supersample (3x)** rendering, and 1-click **Snapshot PNG** export.
  - **3D Policy Duel (Ghost Hologram Overlay)**: Run two controllers head-to-head on the exact same episode seed (e.g., trained RL checkpoint vs. Analytical IK baseline) with a translucent purple ghost overlay and dual goal-distance sparklines.
  - **Custom 3D Target Sandbox**: Reposition `[X, Y, Z]` target coordinates live in 3D space and test controller generalization under mass, friction, and sensor-noise perturbations.
  - **Live Training & Evaluation Studio**: Launch `train.py` runs or `evaluate.py` robustness sweeps / GIF recordings directly from the browser with live streaming console logs.
  - **Analytics & Artifacts Tabs**: Interactive hoverable learning curves (Mean / IQM + 95% bootstrap CI), multi-report OOD robustness comparison charts, media gallery, checkpoint inventory, and YAML preset viewer.
- **YAML-Driven Configs & Reproducibility (`configs/`, `robot_arm_rl/config.py`)**: Typed dataclass configurations saved with environment metadata (`config.yaml`, `metadata.json`) for every run.
- **Algorithms & HER (`robot_arm_rl/algos.py`)**: `tqc` (Truncated Quantile Critics), `sac`, `td3`, `ddpg` with `HerReplayBuffer` (including automatic `learning_starts` guarding across `n_envs`), plus `ppo` with optional `VecNormalize`.
- **Sim-to-Real & Curriculum Wrappers (`robot_arm_rl/wrappers.py`)**:
  - `CurriculumDifficultyWrapper`: Gradually expands object and target spawn ranges from easy to full task difficulty.
  - `RewardShapingWrapper`: Curriculum-annealed dense-to-sparse reward shaping with grasp incentive while preserving `is_success`.
  - `DomainRandomizationWrapper`: Randomizes MuJoCo body masses, contact friction, and joint damping on episode reset.
  - `ActionSmoothingWrapper`: EMA low-pass filtering on Cartesian deltas with optional jerk penalty.
  - `ObservationNoiseWrapper`: Reproducible Gaussian sensor noise for robustness training and evaluation.
  - `MultiModalPixelWrapper` + `MultiModalGoalExtractor` (`robot_arm_rl/networks.py`): Offscreen MuJoCo RGB rendering fused with proprioceptive and goal vectors.
- **Analytical Baseline (`robot_arm_rl/baselines/ik_controller.py`)**: Damped least-squares MuJoCo Jacobian IK (`solve_jacobian_ik_step`) and closed-loop FSM controller (`FetchIKController`) implementing SB3's `.predict()` interface.
- **OOD Robustness & HUD Video (`robot_arm_rl/robustness.py`, `evaluate.py`)**: Perturbation sweeps over observation noise, object mass, surface friction, and action noise, plus HUD-annotated GIF/MP4 rollouts.
- **Statistical Plotting, Tuning & PDF Reporting (`plot_results.py`, `tune.py`, `generate_report.py`)**: IQM / mean learning curves with stratified bootstrap 95% CIs, Markdown/CSV summary tables, Optuna hyperparameter search, and automated 4-page PDF report generation (`results/Robot_Arm_RL_Project_Report.pdf`).

## Tasks

| Task | Env ID | Difficulty | Recommended Preset |
|------|--------|-----------|--------------------|
| Reach | `FetchReach-v4` | Easy | `configs/fetch_reach_sac.yaml` |
| Push | `FetchPush-v4` | Medium | `configs/fetch_push_sac_her.yaml` |
| Pick & Place | `FetchPickAndPlace-v4` | Hard | `configs/fetch_pick_place_tqc_her.yaml` |
| Pick & Place (Curriculum + DR) | `FetchPickAndPlace-v4` | Hard | `configs/fetch_pick_place_curriculum.yaml` |
| Slide | `FetchSlide-v4` | Very Hard | `configs/fetch_slide_tqc_her.yaml` |
| Vision Reach (RGB + State) | `FetchReach-v4` | Medium | `configs/fetch_reach_vision.yaml` |

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Windows cmd.exe:    .\.venv\Scripts\activate.bat
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

> **VS Code**: Open this folder in VS Code (`.vscode/settings.json` and `.vscode/launch.json` are included), press **`Ctrl+Shift+D`**, pick any preset (e.g., **`0. Launch 3D Ultra-HD Dashboard`**), and press **`F5`**.

## Usage

```bash
# 1. Launch the 3D Ultra-HD Robotics Studio Dashboard
python dashboard.py --port 8050

# 2. Train with a YAML preset (TQC + HER on PickAndPlace)
python train.py --config configs/fetch_pick_place_tqc_her.yaml --seed 0

# 3. Quick CLI training (with optional curriculum, DR, or resume)
python train.py --env FetchReach-v4 --algo sac --her --steps 50000 --seed 0

# 4. Evaluate a trained checkpoint and record an annotated GIF
python evaluate.py --model runs/FetchReach-v4/sac_her/seed0/best_model.zip \
    --env FetchReach-v4 --algo sac --episodes 50 --record results/reach.gif

# 5. Benchmark the analytical IK baseline + run OOD robustness sweep
python evaluate.py --baseline ik --env FetchPickAndPlace-v4 --episodes 30 --robustness

# 6. Multi-seed ablation (TQC+HER, SAC+HER, SAC, PPO + IK baseline) & summary export
python run_experiments.py --env FetchPush-v4 --steps 500000 --seeds 0 1 2

# 7. Plot IQM + 95% bootstrap CI learning curves and Markdown/CSV summaries
python plot_results.py --env FetchPush-v4 --stat iqm --ci bootstrap --out results/FetchPush-v4.png

# 8. Optuna hyperparameter tuning (exports best YAML preset)
python tune.py --env FetchPush-v4 --algo tqc --her --trials 12 --steps 50000

# 9. Generate the project flowchart & PDF summary report
python generate_report.py

# 10. Run the full test suite (20 unit & integration tests)
pytest -v
```

## Sample Verified Outputs

| Benchmark / Check | Scope | Result |
|---|---|---|
| Automated Test Suite (`pytest -v`) | Configs, wrappers, CNN, IK, training, dashboard | **20 / 20 passed** |
| Analytical IK Baseline (`FetchReach-v4`) | 5 episodes | **100.0%** success (`0.31 cm` final distance) |
| Analytical IK Baseline (`FetchPickAndPlace-v4`) | 15 episodes nominal | **100.0%** success (`0.58 cm` final distance) |
| HER Ablation (`FetchReach-v4`, 25k steps) | `SAC+HER` vs `SAC` (no HER) vs `PPO` | `SAC+HER`: **95.0%** best (`22,500` steps to 80%) vs `SAC`: **5.0%** vs `PPO`: **5.0%** |
| `SAC+HER` Robustness (`FetchReach-v4`) | 20 episodes/level | **95%** nominal; **85%** at `0.04 m` obs noise; **95%** across mass/friction |
| IK OOD Stress Test (`FetchPickAndPlace-v4`) | Mass `0.5x–4x`, friction `0.4x–2x`, obs noise `0–0.04 m` | **100%** across mass/friction; drops to **6.7%** at `0.01 m` obs noise |

![FetchReach HER Ablation](results/FetchReach-v4.png)

![IK Pick-and-Place OOD Robustness Profile](results/robustness_FetchPickAndPlace-v4_ik.png)

For a full walkthrough, see [Robot_Arm_RL_Project_Report.pdf](results/Robot_Arm_RL_Project_Report.pdf).

## Project Structure

```text
.vscode/                    VS Code interpreter & F5 launch presets
configs/                    YAML experiment presets
results/                    Plots, GIF demos, robustness JSONs, flowchart & PDF report
robot_arm_rl/
  algos.py                  TQC / SAC / TD3 / DDPG / PPO + HER builder & loader
  baselines/
    ik_controller.py        MuJoCo Jacobian IK solver & closed-loop FSM baseline
  callbacks.py              TensorBoard success metrics & curriculum scheduler
  cli.py                    Package console script entry points
  config.py                 Dataclass config loader, validator & metadata writer
  dashboard_server.py       HTTP server, MuJoCo CAD exporter, Duel & Job Manager APIs
  envs.py                   Fetch registry resolver & vectorized env factory
  networks.py               MultiModalGoalExtractor (CNN + MLP fusion)
  plotting.py               IQM, bootstrap CI, learning curves & robustness plots
  robustness.py             OOD stress-testing sweeps & HUD video annotation
  static/                   Ultra-HD 3D Three.js WebGL dashboard & bundled vendor JS
  tuning.py                 Optuna study runner with MedianPruner
  wrappers.py               Curriculum, DR, shaping, smoothing, noise & pixel wrappers
tests/                      Unit & integration tests (incl. test_dashboard.py)
dashboard.py                Launch script for the 3D Ultra-HD Studio Dashboard
evaluate.py                 Policy & IK baseline evaluation, recording & robustness CLI
generate_report.py          Flowchart & ReportLab PDF project report generator
plot_results.py             Multi-seed aggregation & summary table CLI
run_experiments.py          Cross-platform multi-seed ablation driver
run_experiments.sh          Bash wrapper delegating to run_experiments.py
train.py                    Training CLI (with --resume checkpoint support)
tune.py                     Optuna hyperparameter search CLI
```
