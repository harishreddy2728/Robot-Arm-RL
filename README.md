# Robot Arm RL: Fetch Manipulation Suite & 3D Studio

Reinforcement learning, classical control, out-of-distribution (OOD) robustness benchmarking, and an **Ultra-HD 3D WebGL Studio** for a simulated 7-DoF Fetch robot arm using **MuJoCo**, **Gymnasium-Robotics**, **Stable-Baselines3**, **SB3-Contrib**, and **Three.js**.

![3D Ultra-HD Robotics Studio Dashboard](results/dashboard_3d_studio.png)

---

## Demonstration GIFs

| Pick & Place (Analytical IK + FSM Baseline) | Reach (Trained SAC + HER Policy) |
|---|---|
| ![Pick and Place Demo](results/ik_pickplace.gif) | ![SAC+HER Reach Demo](results/reach_sac_her.gif) |
| **100.0% success** · `0.58 cm` mean final distance | **100.0% rollout success** (`95.0%` eval over 20 eps) · `2.21 cm` final distance |

---

## System Architecture

![System Architecture Diagram](results/architecture_diagram.png)

---

## Features

- **Ultra-HD 3D WebGL Studio Dashboard (`dashboard.py`)**:
  - Real-time Three.js WebGL2 digital twin built directly from the Fetch robot's MuJoCo CAD meshes (`robot0:base_link`, torso, head, 7-DoF arm links, articulated gripper fingers, table, and object cube).
  - **PBR Post-Processing**: `ACESFilmicToneMapping`, `PCFSoftShadowMap` (2048×2048), studio HDRI (`RoomEnvironment`), procedural micro-roughness textures, `EffectComposer` + `UnrealBloomPass` + `OutputPass`, selectable **HD (1x) / Ultra-HD (2x) / 4K Supersample (3x)**, and 1-click **Snapshot PNG** export.
  - **3D Policy Duel (Ghost Hologram Overlay)**: Compare any two policies head-to-head on the exact same episode seed with a translucent purple ghost overlay and dual goal-distance sparklines.
  - **Custom 3D Target Sandbox**: Move `[X, Y, Z]` target coordinates live in 3D space and test generalization under mass, friction, and sensor noise perturbations.
  - **Live Training & Eval Job Studio**: Start `train.py` runs or `evaluate.py` robustness sweeps / GIF recordings directly from the browser with live streaming console logs.
- **Goal-Conditioned RL + HER (`robot_arm_rl/algos.py`)**:
  - Supports **TQC** (`sb3-contrib`), **SAC**, **TD3**, **DDPG** with **Hindsight Experience Replay (`HerReplayBuffer`)**, plus **PPO** (`VecNormalize` option) and automatic `learning_starts` guarding across parallel `VecEnv` workers.
- **Sim-to-Real & Curriculum Wrappers (`robot_arm_rl/wrappers.py`, `robot_arm_rl/networks.py`)**:
  - `CurriculumDifficultyWrapper`: Gradually expands object and target spawn ranges from easy to full task difficulty.
  - `RewardShapingWrapper`: Curriculum-annealed dense-to-sparse reward shaping with grasp incentive while preserving `is_success`.
  - `DomainRandomizationWrapper`: Randomizes MuJoCo body masses, contact friction, and joint damping on reset.
  - `ActionSmoothingWrapper` & `ObservationNoiseWrapper`: EMA Cartesian action filtering with jerk metrics and reproducible Gaussian sensor noise.
  - `MultiModalPixelWrapper` + `MultiModalGoalExtractor`: Offscreen MuJoCo RGB camera rendering fused via CNN + MLP with state and goal vectors.
- **Classical Analytical Baseline (`robot_arm_rl/baselines/ik_controller.py`)**:
  - Damped least-squares MuJoCo Jacobian IK (`solve_jacobian_ik_step` via `mj_jacSite`) and closed-loop FSM controller (`FetchIKController`) for Reach, Push, Pick-and-Place, and Slide.
- **OOD Robustness, Optuna Tuning, Plots & PDF Report**:
  - Automated stress sweeps across observation noise, mass, friction, and action noise (`evaluate.py --robustness`), IQM + 95% bootstrap CI learning curves (`plot_results.py`), Optuna tuning (`tune.py`), and automated 4-page PDF reporting (`generate_report.py` → [Robot_Arm_RL_Project_Report.pdf](results/Robot_Arm_RL_Project_Report.pdf)).

---

## Supported Tasks & Presets

| Task | Env ID | Difficulty | Preset Config |
|------|--------|-----------|---------------|
| Reach | `FetchReach-v4` | Easy | `configs/fetch_reach_sac.yaml` |
| Push | `FetchPush-v4` | Medium | `configs/fetch_push_sac_her.yaml` |
| Pick & Place | `FetchPickAndPlace-v4` | Hard | `configs/fetch_pick_place_tqc_her.yaml` |
| Pick & Place (Curriculum + DR) | `FetchPickAndPlace-v4` | Hard | `configs/fetch_pick_place_curriculum.yaml` |
| Slide | `FetchSlide-v4` | Very Hard | `configs/fetch_slide_tqc_her.yaml` |
| Vision Reach (RGB + State) | `FetchReach-v4` | Medium | `configs/fetch_reach_vision.yaml` |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create & activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Windows cmd.exe:    .\.venv\Scripts\activate.bat
# Linux / macOS:      source .venv/bin/activate

# 3. Install dependencies and package
pip install -r requirements.txt
pip install -e . --no-deps
```

> **VS Code**: Open the folder in VS Code (`.vscode/settings.json` and `.vscode/launch.json` are included), press **`Ctrl+Shift+D`**, pick **`0. Launch 3D Ultra-HD Dashboard`** (or any training/test preset), and press **`F5`**.

---

## Quick Usage

```bash
# Launch the 3D Ultra-HD Robotics Studio Dashboard
python dashboard.py --port 8050

# Train using a YAML preset (TQC + HER on PickAndPlace)
python train.py --config configs/fetch_pick_place_tqc_her.yaml --seed 0

# Train FetchReach with SAC + HER
python train.py --config configs/fetch_reach_sac.yaml --steps 25000 --seed 0

# Evaluate a trained policy & record HUD-annotated GIF
python evaluate.py --model runs/FetchReach-v4/sac_her/seed0/best_model.zip \
    --env FetchReach-v4 --algo sac --episodes 50 --record results/reach_sac_her.gif

# Run analytical IK baseline + OOD robustness stress sweep
python evaluate.py --baseline ik --env FetchPickAndPlace-v4 --episodes 15 --robustness

# Run multi-seed ablation & plot IQM + 95% bootstrap CI learning curves
python run_experiments.py --env FetchPush-v4 --steps 500000 --seeds 0 1 2
python plot_results.py --env FetchPush-v4 --stat iqm --ci bootstrap --out results/FetchPush-v4.png

# Optuna hyperparameter optimization & PDF report generation
python tune.py --env FetchPush-v4 --algo tqc --her --trials 12 --steps 50000
python generate_report.py

# Run all 20 unit & integration tests
pytest -v
```

---

## Training Graphs & Performance Comparisons

### Quantitative Benchmark Summary

| Method / Benchmark | Task | Scope | Final / Nominal Success | Key Finding |
|---|---|---|---|---|
| **SAC + HER** | `FetchReach-v4` | 25k steps | **95.0% best** (`22,500` steps to 80%) | HER enables rapid sparse-reward learning |
| **SAC (no HER)** | `FetchReach-v4` | 25k steps | **5.0%** | Sparse rewards stall without HER relabeling |
| **PPO Baseline** | `FetchReach-v4` | 25k steps | **5.0%** | On-policy sample efficiency lags HER |
| **Analytical IK + FSM** | `FetchReach-v4` | 5 episodes | **100.0%** (`0.31 cm` error) | Optimal under clean state observations |
| **Analytical IK + FSM** | `FetchPickAndPlace-v4` | 15 episodes | **100.0%** (`0.58 cm` error) | Robust to mass/friction; drops to **6.7%** at `0.01 m` obs noise |
| **SAC + HER (OOD)** | `FetchReach-v4` | 20 eps/level | **95.0%** nominal | Retains **85.0%** success even at `0.04 m` obs noise |
| **Automated Test Suite** | All modules | `pytest -v` | **20 / 20 passed** | Configs, wrappers, CNN, IK, training & dashboard APIs |

### Multi-Algorithm Learning Curve (`FetchReach-v4`: SAC+HER vs. SAC vs. PPO vs. IK Baseline)

![FetchReach HER Ablation Learning Curve](results/FetchReach-v4.png)

### Out-of-Distribution (OOD) Robustness Comparison

| SAC + HER (`FetchReach-v4`) — Noise-Resilient | Analytical IK + FSM (`FetchPickAndPlace-v4`) — Clean-Optimal |
|---|---|
| ![SAC+HER Robustness](results/robustness_FetchReach-v4_sac_her.png) | ![IK PickPlace Robustness](results/robustness_FetchPickAndPlace-v4_ik.png) |

---

## Project Structure

```text
.vscode/                    VS Code interpreter & F5 launch presets
configs/                    YAML experiment presets (Reach, Push, PickPlace, Slide, Vision)
results/                    Screenshots, architecture diagram, plots, GIFs, summaries & PDF report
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
tests/                      Unit & integration tests (20 tests)
dashboard.py                Launch script for the 3D Ultra-HD Studio Dashboard
evaluate.py                 Policy & IK baseline evaluation, recording & robustness CLI
generate_arch_diagram.py    System architecture diagram generator
generate_report.py          Flowchart & ReportLab PDF project report generator
plot_results.py             Multi-seed aggregation & summary table CLI
run_experiments.py          Cross-platform multi-seed ablation driver
run_experiments.sh          Bash wrapper delegating to run_experiments.py
train.py                    Training CLI (with --resume checkpoint support)
tune.py                     Optuna hyperparameter search CLI
```

## License

Released under the [MIT License](LICENSE).
