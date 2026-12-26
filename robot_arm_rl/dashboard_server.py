"""Backend HTTP server, MuJoCo 3D CAD mesh/rollout exporter, job runner, and results aggregator."""
from __future__ import annotations

import json
import mimetypes
import subprocess
import sys
import threading
import time
from collections import deque
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import yaml

from robot_arm_rl.algos import load_model
from robot_arm_rl.baselines import FetchIKController
from robot_arm_rl.envs import resolve_fetch_env_id
from robot_arm_rl.plotting import bootstrap_ci, interquartile_mean, summarize_variants
from robot_arm_rl.wrappers import DomainRandomizationWrapper, ObservationNoiseWrapper

gym.register_envs(gymnasium_robotics)

_SCENE_CACHE: dict[str, dict[str, Any]] = {}
_STATIC_DIR = Path(__file__).resolve().parent / "static"


class JobManager:
    """Manages one background training or evaluation subprocess with live log capture."""

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._logs: deque[str] = deque(maxlen=150)
        self._state: dict[str, Any] = {
            "status": "idle",
            "kind": None,
            "command": "",
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
        }

    def _reader(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    self._logs.append(line.rstrip("\r\n"))
            rc = proc.wait()
        except Exception as exc:
            rc = -1
            with self._lock:
                self._logs.append(f"[job error] {exc}")
        with self._lock:
            self._state["exit_code"] = rc
            self._state["finished_at"] = time.time()
            if self._state["status"] == "running":
                self._state["status"] = "completed" if rc == 0 else "failed"
            self._proc = None

    def start(self, kind: str, cmd: list[str]) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("A background job is already running. Stop it first.")
            self._logs.clear()
            self._state = {
                "status": "running",
                "kind": kind,
                "command": " ".join(cmd),
                "started_at": time.time(),
                "finished_at": None,
                "exit_code": None,
            }
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            t = threading.Thread(target=self._reader, args=(self._proc,), daemon=True)
            t.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                self._state["status"] = "stopped"
                self._state["finished_at"] = time.time()
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = None
            if self._state["started_at"] is not None:
                end = self._state["finished_at"] or time.time()
                elapsed = round(end - self._state["started_at"], 1)
            return {
                **self._state,
                "elapsed_sec": elapsed,
                "logs": list(self._logs),
            }


def _mat_to_xyzw(mat9: np.ndarray) -> list[float]:
    """Convert MuJoCo row-major 3x3 rotation matrix to Three.js [x, y, z, w] quaternion."""
    q_wxyz = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_wxyz, np.asarray(mat9, dtype=np.float64))
    return [round(float(q_wxyz[1]), 5), round(float(q_wxyz[2]), 5), round(float(q_wxyz[3]), 5), round(float(q_wxyz[0]), 5)]


def extract_scene_assets(env_id: str = "FetchPickAndPlace-v4") -> dict[str, Any]:
    """Extract Fetch MuJoCo visual CAD meshes, boxes, materials, and metadata."""
    resolved = resolve_fetch_env_id(env_id)
    if resolved in _SCENE_CACHE:
        return _SCENE_CACHE[resolved]

    env = gym.make(resolved)
    try:
        env.reset(seed=0)
        m, d = env.unwrapped.model, env.unwrapped.data
        geoms: list[dict[str, Any]] = []

        for gid in range(m.ngeom):
            if int(m.geom_group[gid]) != 0:
                continue
            body_id = int(m.geom_bodyid[gid])
            body_name = m.body(body_id).name
            geom_name = m.geom(gid).name or body_name
            if body_name in {"world", "robot0:mocap"} or geom_name == "floor0":
                continue

            gtype = int(m.geom_type[gid])
            rgba = [round(float(c), 4) for c in m.geom_rgba[gid]]
            pos = [round(float(x), 5) for x in d.geom_xpos[gid]]
            quat = _mat_to_xyzw(d.geom_xmat[gid])

            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gid])
                v_adr = int(m.mesh_vertadr[mid])
                v_num = int(m.mesh_vertnum[mid])
                f_adr = int(m.mesh_faceadr[mid])
                f_num = int(m.mesh_facenum[mid])

                verts = np.round(m.mesh_vert[v_adr : v_adr + v_num], 5).ravel().tolist()
                faces = m.mesh_face[f_adr : f_adr + f_num].astype(int).ravel().tolist()
                geoms.append(
                    {
                        "gid": gid,
                        "name": geom_name,
                        "body": body_name,
                        "kind": "mesh",
                        "rgba": rgba,
                        "pos": pos,
                        "quat": quat,
                        "vertices": verts,
                        "indices": faces,
                    }
                )
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                size = [round(float(s), 5) for s in m.geom_size[gid]]
                geoms.append(
                    {
                        "gid": gid,
                        "name": geom_name,
                        "body": body_name,
                        "kind": "box",
                        "rgba": rgba,
                        "pos": pos,
                        "quat": quat,
                        "half_extents": size,
                    }
                )

        payload = {
            "env_id": resolved,
            "has_object": bool(getattr(env.unwrapped, "has_object", False)),
            "distance_threshold": float(getattr(env.unwrapped, "distance_threshold", 0.05)),
            "geoms": geoms,
        }
        _SCENE_CACHE[resolved] = payload
        return payload
    finally:
        env.close()


def _extract_joint_telemetry(u_env: Any) -> dict[str, float]:
    m, d = u_env.model, u_env.data
    tracked = {
        "torso_lift": "robot0:torso_lift_joint",
        "shoulder_pan": "robot0:shoulder_pan_joint",
        "shoulder_lift": "robot0:shoulder_lift_joint",
        "elbow_flex": "robot0:elbow_flex_joint",
        "wrist_flex": "robot0:wrist_flex_joint",
        "r_finger": "robot0:r_gripper_finger_joint",
        "l_finger": "robot0:l_gripper_finger_joint",
    }
    out: dict[str, float] = {}
    for label, jname in tracked.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = int(m.jnt_qposadr[jid])
            out[label] = round(float(d.qpos[qadr]), 4)
    return out


def _resolve_policy(
    resolved_env: str,
    controller: str,
    model_path: str | None,
    algo: str | None,
    project_root: Path | None,
) -> tuple[Any, str]:
    if controller == "model" and model_path:
        resolved_model = Path(model_path)
        if project_root is not None and not resolved_model.is_absolute():
            resolved_model = (project_root / resolved_model).resolve()
        if not resolved_model.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        inferred_algo = algo or _infer_algo_from_path(resolved_model)
        policy = load_model(resolved_model, algo_name=inferred_algo, env_id=resolved_env)
        label = f"{inferred_algo.upper()} ({resolved_model.parent.parent.name}/{resolved_model.parent.name})"
        return policy, label
    return FetchIKController(env_id=resolved_env), "Analytical IK + FSM"


def simulate_rollout(
    env_id: str = "FetchPickAndPlace-v4",
    controller: str = "ik",
    model_path: str | None = None,
    algo: str | None = None,
    seed: int = 0,
    obs_noise_std: float = 0.0,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    custom_goal: list[float] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run one MuJoCo episode and export per-step 3D geom transforms + telemetry."""
    resolved = resolve_fetch_env_id(env_id)
    scene = extract_scene_assets(resolved)
    tracked_gids = [g["gid"] for g in scene["geoms"]]

    base_env = gym.make(resolved)
    env: gym.Env = base_env
    dr_wrapper: DomainRandomizationWrapper | None = None
    if mass_scale != 1.0 or friction_scale != 1.0:
        dr_wrapper = DomainRandomizationWrapper(env, enabled=False)
        env = dr_wrapper
    if obs_noise_std > 0.0:
        env = ObservationNoiseWrapper(env, noise_std=obs_noise_std)

    policy, policy_label = _resolve_policy(resolved, controller, model_path, algo, project_root)

    frames: list[dict[str, Any]] = []
    total_reward = 0.0
    total_jerk = 0.0
    try:
        if dr_wrapper is not None:
            dr_wrapper.set_scales(mass_scale=mass_scale, friction_scale=friction_scale)
        obs, _ = env.reset(seed=seed)

        u = base_env.unwrapped
        if custom_goal is not None and len(custom_goal) == 3:
            u.goal = np.array(custom_goal, dtype=np.float64)
            obs = u._get_obs()
            if obs_noise_std > 0.0 and hasattr(env, "observation"):
                obs = env.observation(obs)

        if hasattr(policy, "reset"):
            policy.reset()

        d = u.data
        prev_grip = np.asarray(obs["observation"][:3], dtype=np.float64)
        prev_action = np.zeros(4, dtype=np.float64)

        def _capture_step(step_idx: int, action: list[float], reward: float, is_success: bool) -> dict[str, Any]:
            nonlocal prev_grip
            geom_poses = {}
            for gid in tracked_gids:
                pos = [round(float(x), 5) for x in d.geom_xpos[gid]]
                quat = _mat_to_xyzw(d.geom_xmat[gid])
                geom_poses[str(gid)] = pos + quat

            grip_pos_arr = np.asarray(obs["observation"][:3], dtype=np.float64)
            ee_speed = float(np.linalg.norm(grip_pos_arr - prev_grip) / 0.04)  # m/s (~25Hz Fetch control)
            prev_grip = grip_pos_arr.copy()

            grip_pos = [round(float(x), 5) for x in grip_pos_arr]
            ag = [round(float(x), 5) for x in obs["achieved_goal"]]
            dg = [round(float(x), 5) for x in obs["desired_goal"]]
            dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
            return {
                "step": step_idx,
                "geoms": geom_poses,
                "grip_pos": grip_pos,
                "achieved_goal": ag,
                "desired_goal": dg,
                "action": [round(float(a), 4) for a in action],
                "reward": round(float(reward), 4),
                "goal_dist_cm": round(dist * 100.0, 2),
                "ee_speed_mps": round(ee_speed, 3),
                "is_success": bool(is_success),
                "joints": _extract_joint_telemetry(u),
            }

        init_dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        init_success = init_dist < float(getattr(u, "distance_threshold", 0.05))
        frames.append(_capture_step(0, [0.0, 0.0, 0.0, 0.0], 0.0, init_success))

        done = False
        step_idx = 0
        final_info: dict[str, Any] = {}
        while not done and step_idx < 100:
            action, _ = policy.predict(obs, deterministic=True)
            act_arr = np.asarray(action, dtype=np.float64)
            total_jerk += float(np.sum((act_arr - prev_action) ** 2))
            prev_action = act_arr.copy()

            obs, reward, terminated, truncated, final_info = env.step(action)
            step_idx += 1
            total_reward += float(reward)
            done = terminated or truncated
            frames.append(
                _capture_step(
                    step_idx,
                    act_arr.tolist(),
                    float(reward),
                    bool(final_info.get("is_success", False)),
                )
            )

        return {
            "env_id": resolved,
            "controller": policy_label,
            "seed": seed,
            "params": {
                "obs_noise_std": obs_noise_std,
                "mass_scale": mass_scale,
                "friction_scale": friction_scale,
                "custom_goal": custom_goal,
            },
            "summary": {
                "steps": len(frames) - 1,
                "total_reward": round(total_reward, 3),
                "mean_jerk": round(total_jerk / max(1, len(frames) - 1), 4),
                "final_success": bool(frames[-1]["is_success"]),
                "final_goal_dist_cm": frames[-1]["goal_dist_cm"],
            },
            "frames": frames,
        }
    finally:
        env.close()


def simulate_duel(
    env_id: str,
    controller_a: str,
    model_path_a: str | None,
    algo_a: str | None,
    controller_b: str,
    model_path_b: str | None,
    algo_b: str | None,
    seed: int = 0,
    obs_noise_std: float = 0.0,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    custom_goal: list[float] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run two policies head-to-head on the exact same episode seed and physics."""
    primary = simulate_rollout(
        env_id=env_id,
        controller=controller_a,
        model_path=model_path_a,
        algo=algo_a,
        seed=seed,
        obs_noise_std=obs_noise_std,
        mass_scale=mass_scale,
        friction_scale=friction_scale,
        custom_goal=custom_goal,
        project_root=project_root,
    )
    ghost = simulate_rollout(
        env_id=env_id,
        controller=controller_b,
        model_path=model_path_b,
        algo=algo_b,
        seed=seed,
        obs_noise_std=obs_noise_std,
        mass_scale=mass_scale,
        friction_scale=friction_scale,
        custom_goal=custom_goal,
        project_root=project_root,
    )
    return {"primary": primary, "ghost": ghost}


def _infer_algo_from_path(model_path: Path) -> str:
    cfg_path = model_path.parent / "config.yaml"
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if "algo" in raw and "name" in raw["algo"]:
            return str(raw["algo"]["name"])
    variant_name = model_path.parent.parent.name.lower()
    for candidate in ("tqc", "sac", "td3", "ddpg", "ppo"):
        if variant_name.startswith(candidate):
            return candidate
    return "sac"


def collect_dashboard_data(project_root: Path) -> dict[str, Any]:
    """Scan runs/, results/, and configs/ to build complete dashboard telemetry."""
    runs_dir = project_root / "runs"
    results_dir = project_root / "results"
    configs_dir = project_root / "configs"

    environments: dict[str, Any] = {}
    checkpoints: list[dict[str, Any]] = []
    total_runs = 0
    total_timesteps = 0
    best_overall_success = 0.0

    if runs_dir.exists():
        for env_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
            variants_data = []
            try:
                summaries = summarize_variants(env_dir)
            except Exception:
                summaries = []

            for s in summaries:
                mat = s["succ_mat"]
                mean_c, low_c, high_c = bootstrap_ci(mat, stat_fn=np.mean)
                iqm_c = interquartile_mean(mat, axis=0)
                total_runs += s["n_seeds"]
                total_timesteps += int(s["max_steps"]) * int(s["n_seeds"])
                best_overall_success = max(best_overall_success, float(s["best_success_mean"]))
                variants_data.append(
                    {
                        "variant": s["variant"],
                        "n_seeds": s["n_seeds"],
                        "max_steps": s["max_steps"],
                        "final_success_mean": round(s["final_success_mean"], 4),
                        "final_success_std": round(s["final_success_std"], 4),
                        "final_success_iqm": round(s["final_success_iqm"], 4),
                        "best_success_mean": round(s["best_success_mean"], 4),
                        "best_success_std": round(s["best_success_std"], 4),
                        "steps_to_80pct": s["steps_to_80pct"],
                        "timesteps": [int(t) for t in s["timesteps"]],
                        "mean_curve": [round(float(v), 4) for v in mean_c],
                        "iqm_curve": [round(float(v), 4) for v in iqm_c],
                        "ci_low": [round(float(v), 4) for v in low_c],
                        "ci_high": [round(float(v), 4) for v in high_c],
                    }
                )

            seed_runs = []
            for variant_dir in sorted(p for p in env_dir.iterdir() if p.is_dir()):
                for seed_dir in sorted(variant_dir.glob("seed*")):
                    meta = {}
                    meta_file = seed_dir / "metadata.json"
                    if meta_file.exists():
                        try:
                            meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        except Exception:
                            meta = {}
                    cfg_text = ""
                    cfg_file = seed_dir / "config.yaml"
                    if cfg_file.exists():
                        cfg_text = cfg_file.read_text(encoding="utf-8")

                    for ckpt_name in ("best_model.zip", "final_model.zip"):
                        ckpt_file = seed_dir / ckpt_name
                        if ckpt_file.exists():
                            rel = ckpt_file.relative_to(project_root).as_posix()
                            checkpoints.append(
                                {
                                    "env_id": env_dir.name,
                                    "variant": variant_dir.name,
                                    "seed": seed_dir.name,
                                    "file": ckpt_name,
                                    "path": rel,
                                    "algo": _infer_algo_from_path(ckpt_file),
                                    "size_kb": round(ckpt_file.stat().st_size / 1024.0, 1),
                                }
                            )
                    seed_runs.append(
                        {
                            "variant": variant_dir.name,
                            "seed": seed_dir.name,
                            "has_eval": (seed_dir / "evaluations.npz").exists(),
                            "has_best_model": (seed_dir / "best_model.zip").exists(),
                            "metadata": meta,
                            "config_yaml": cfg_text,
                        }
                    )

            environments[env_dir.name] = {
                "env_id": env_dir.name,
                "variants": variants_data,
                "runs": seed_runs,
            }

    robustness_reports = []
    media_files = []
    summary_tables = []
    if results_dir.exists():
        for p in sorted(results_dir.iterdir()):
            if not p.is_file():
                continue
            rel = p.relative_to(project_root).as_posix()
            if p.suffix.lower() == ".json" and "robustness" in p.name.lower():
                try:
                    robustness_reports.append({"file": p.name, "path": rel, "data": json.loads(p.read_text("utf-8"))})
                except Exception:
                    pass
            elif p.suffix.lower() in {".png", ".gif", ".mp4", ".webp"}:
                media_files.append(
                    {
                        "name": p.name,
                        "path": rel,
                        "kind": p.suffix.lower().lstrip("."),
                        "size_kb": round(p.stat().st_size / 1024.0, 1),
                    }
                )
            elif p.suffix.lower() in {".md", ".csv"}:
                summary_tables.append(
                    {
                        "name": p.name,
                        "path": rel,
                        "content": p.read_text(encoding="utf-8"),
                    }
                )

    presets = []
    if configs_dir.exists():
        for p in sorted(configs_dir.glob("*.yaml")):
            presets.append({"name": p.name, "content": p.read_text(encoding="utf-8")})

    return {
        "kpis": {
            "environments_trained": len(environments),
            "total_seed_runs": total_runs,
            "total_timesteps": total_timesteps,
            "best_success_rate": round(best_overall_success, 4),
            "checkpoints_available": len(checkpoints),
            "robustness_reports": len(robustness_reports),
            "media_outputs": len(media_files),
        },
        "available_tasks": [
            "FetchReach-v4",
            "FetchPush-v4",
            "FetchPickAndPlace-v4",
            "FetchSlide-v4",
        ],
        "environments": environments,
        "checkpoints": checkpoints,
        "robustness_reports": robustness_reports,
        "media_files": media_files,
        "summary_tables": summary_tables,
        "presets": presets,
    }


def _parse_custom_goal(qs: dict[str, list[str]]) -> list[float] | None:
    if "goal_x" in qs and "goal_y" in qs and "goal_z" in qs:
        return [float(qs["goal_x"][0]), float(qs["goal_y"][0]), float(qs["goal_z"][0])]
    return None


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the 3D WebGL dashboard, JSON APIs, and job runner."""

    def __init__(self, *args, project_root: Path, job_manager: JobManager, **kwargs):
        self.project_root = project_root
        self.job_manager = job_manager
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args) -> None:
        return

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in {"/", "/index.html"}:
                html = (_STATIC_DIR / "dashboard.html").read_bytes()
                self._send_bytes(html, "text/html; charset=utf-8")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                target = (_STATIC_DIR / rel).resolve()
                if not target.is_relative_to(_STATIC_DIR.resolve()) or not target.is_file():
                    self._send_json({"error": "Static asset not found"}, status=404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                self._send_bytes(target.read_bytes(), ctype)
                return

            if path == "/api/overview":
                self._send_json(collect_dashboard_data(self.project_root))
                return

            if path == "/api/scene":
                env_id = qs.get("env_id", ["FetchPickAndPlace-v4"])[0]
                self._send_json(extract_scene_assets(env_id))
                return

            if path == "/api/rollout":
                env_id = qs.get("env_id", ["FetchPickAndPlace-v4"])[0]
                controller = qs.get("controller", ["ik"])[0]
                model_path = qs.get("model_path", [None])[0]
                algo = qs.get("algo", [None])[0]
                seed = int(qs.get("seed", ["0"])[0])
                obs_noise = float(qs.get("obs_noise", ["0.0"])[0])
                mass_scale = float(qs.get("mass_scale", ["1.0"])[0])
                friction_scale = float(qs.get("friction_scale", ["1.0"])[0])
                payload = simulate_rollout(
                    env_id=env_id,
                    controller=controller,
                    model_path=model_path,
                    algo=algo,
                    seed=seed,
                    obs_noise_std=obs_noise,
                    mass_scale=mass_scale,
                    friction_scale=friction_scale,
                    custom_goal=_parse_custom_goal(qs),
                    project_root=self.project_root,
                )
                self._send_json(payload)
                return

            if path == "/api/duel":
                env_id = qs.get("env_id", ["FetchPickAndPlace-v4"])[0]
                payload = simulate_duel(
                    env_id=env_id,
                    controller_a=qs.get("controller_a", ["ik"])[0],
                    model_path_a=qs.get("model_path_a", [None])[0],
                    algo_a=qs.get("algo_a", [None])[0],
                    controller_b=qs.get("controller_b", ["ik"])[0],
                    model_path_b=qs.get("model_path_b", [None])[0],
                    algo_b=qs.get("algo_b", [None])[0],
                    seed=int(qs.get("seed", ["0"])[0]),
                    obs_noise_std=float(qs.get("obs_noise", ["0.0"])[0]),
                    mass_scale=float(qs.get("mass_scale", ["1.0"])[0]),
                    friction_scale=float(qs.get("friction_scale", ["1.0"])[0]),
                    custom_goal=_parse_custom_goal(qs),
                    project_root=self.project_root,
                )
                self._send_json(payload)
                return

            if path == "/api/jobs/status":
                self._send_json(self.job_manager.status())
                return

            if path == "/api/file":
                rel = qs.get("path", [""])[0]
                if not rel:
                    self._send_json({"error": "Missing path parameter"}, status=400)
                    return
                target = (self.project_root / rel).resolve()
                allowed_roots = [(self.project_root / "runs").resolve(), (self.project_root / "results").resolve()]
                if not any(target.is_relative_to(r) for r in allowed_roots) or not target.is_file():
                    self._send_json({"error": "File not found or access denied"}, status=404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                self._send_bytes(target.read_bytes(), ctype)
                return

            self._send_json({"error": f"Unknown route: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/jobs/train":
                env_id = str(body.get("env_id", "FetchReach-v4"))
                algo = str(body.get("algo", "tqc"))
                steps = int(body.get("steps", 10000))
                seed = int(body.get("seed", 0))
                n_envs = int(body.get("n_envs", 4))
                her = bool(body.get("her", True))
                curriculum = bool(body.get("curriculum", False))
                domain_rand = bool(body.get("domain_rand", False))

                cmd = [
                    sys.executable,
                    "train.py",
                    "--env",
                    env_id,
                    "--algo",
                    algo,
                    "--steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "--n-envs",
                    str(n_envs),
                    "--no-progress",
                ]
                if her and algo != "ppo":
                    cmd.append("--her")
                if curriculum:
                    cmd.append("--curriculum")
                if domain_rand:
                    cmd.append("--domain-rand")
                self._send_json(self.job_manager.start("train", cmd))
                return

            if path == "/api/jobs/evaluate":
                env_id = str(body.get("env_id", "FetchReach-v4"))
                mode = str(body.get("mode", "ik"))
                episodes = int(body.get("episodes", 15))
                robustness = bool(body.get("robustness", True))
                record_gif = bool(body.get("record_gif", False))

                cmd = [sys.executable, "evaluate.py", "--env", env_id, "--episodes", str(episodes)]
                if mode == "ik":
                    cmd.extend(["--baseline", "ik"])
                    tag = "ik"
                else:
                    model_path = str(body.get("model_path", ""))
                    algo = str(body.get("algo", "sac"))
                    cmd.extend(["--model", model_path, "--algo", algo])
                    tag = algo

                if robustness:
                    cmd.extend(["--robustness", "--out-json", f"results/robustness_{env_id}_{tag}.json"])
                elif record_gif:
                    cmd.extend(["--record", f"results/{env_id}_{tag}_rollout.gif"])

                self._send_json(self.job_manager.start("evaluate", cmd))
                return

            if path == "/api/jobs/stop":
                self._send_json(self.job_manager.stop())
                return

            self._send_json({"error": f"Unknown POST route: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8050,
    project_root: str | Path = ".",
) -> ThreadingHTTPServer:
    root = Path(project_root).resolve()
    job_manager = JobManager(root)
    handler = partial(DashboardHandler, project_root=root, job_manager=job_manager)
    return ThreadingHTTPServer((host, port), handler)
