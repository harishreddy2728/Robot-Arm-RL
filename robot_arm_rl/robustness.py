"""Policy evaluation, HUD-annotated video recording, and OOD robustness stress-testing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from PIL import Image, ImageDraw

from robot_arm_rl.config import WrapperConfig
from robot_arm_rl.envs import resolve_fetch_env_id
from robot_arm_rl.wrappers import DomainRandomizationWrapper, MultiModalPixelWrapper, ObservationNoiseWrapper

gym.register_envs(gymnasium_robotics)


def _annotate_frame(
    frame: np.ndarray,
    ep: int,
    step: int,
    goal_dist: float,
    is_success: bool,
    label: str,
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    badge = "SUCCESS" if is_success else "ACTIVE"
    color = (46, 204, 113) if is_success else (241, 196, 15)
    draw.rectangle([(8, 8), (330, 62)], fill=(15, 20, 28))
    draw.text((16, 14), f"{label} | Ep {ep + 1} Step {step}", fill=(240, 244, 248))
    draw.text((16, 36), f"Goal dist: {goal_dist * 100:.1f} cm | {badge}", fill=color)
    return np.asarray(img, dtype=np.uint8)


def evaluate_policy(
    policy: Any,
    env_id: str,
    episodes: int = 50,
    seed: int = 123,
    obs_noise_std: float = 0.0,
    action_noise_std: float = 0.0,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    damping_scale: float = 1.0,
    use_images: bool = False,
    image_size: int = 84,
    record_path: str | Path | None = None,
    record_episodes: int = 3,
    render: bool = False,
    policy_label: str = "Policy",
) -> dict[str, Any]:
    """Evaluate an RL policy or scripted controller under nominal or perturbed physics."""
    resolved_id = resolve_fetch_env_id(env_id)
    render_mode = "rgb_array" if (record_path or use_images) else ("human" if render else None)
    base_env = gym.make(resolved_id, render_mode=render_mode)

    env: gym.Env = base_env
    dr_wrapper: DomainRandomizationWrapper | None = None
    if mass_scale != 1.0 or friction_scale != 1.0 or damping_scale != 1.0:
        dr_wrapper = DomainRandomizationWrapper(env, enabled=False)
        env = dr_wrapper
    if obs_noise_std > 0.0:
        env = ObservationNoiseWrapper(env, noise_std=obs_noise_std)
    if use_images:
        env = MultiModalPixelWrapper(env, image_size=image_size)

    rng = np.random.default_rng(seed)
    successes, returns, lengths, final_dists, jerks = [], [], [], [], []
    frames: list[np.ndarray] = []

    try:
        for ep in range(episodes):
            if dr_wrapper is not None:
                dr_wrapper.set_scales(
                    mass_scale=mass_scale,
                    friction_scale=friction_scale,
                    damping_scale=damping_scale,
                )
            obs, _ = env.reset(seed=seed + ep)
            if hasattr(policy, "reset") and callable(policy.reset):
                policy.reset()

            done = False
            ep_ret = 0.0
            step_idx = 0
            ep_jerks = []
            prev_action = np.zeros(env.action_space.shape, dtype=np.float32)
            info: dict[str, Any] = {}

            while not done:
                action, _ = policy.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32)
                if action_noise_std > 0.0:
                    action = np.clip(
                        action + rng.normal(0.0, action_noise_std, size=action.shape).astype(np.float32),
                        env.action_space.low,
                        env.action_space.high,
                    )
                ep_jerks.append(float(np.sum((action - prev_action) ** 2)))
                prev_action = action.copy()

                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                step_idx += 1
                done = terminated or truncated

                if record_path and ep < record_episodes:
                    frame = base_env.render()
                    if frame is not None:
                        dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
                        frames.append(
                            _annotate_frame(
                                frame,
                                ep=ep,
                                step=step_idx,
                                goal_dist=dist,
                                is_success=bool(info.get("is_success", False)),
                                label=policy_label,
                            )
                        )

            successes.append(float(info.get("is_success", 0.0)))
            returns.append(ep_ret)
            lengths.append(step_idx)
            final_dists.append(float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])))
            jerks.append(float(np.mean(ep_jerks)) if ep_jerks else 0.0)
    finally:
        env.close()

    if record_path and frames:
        import imageio

        out_file = Path(record_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fps = 25
        if out_file.suffix.lower() == ".gif":
            imageio.mimsave(out_file, frames[::2], fps=fps // 2)
        else:
            imageio.mimsave(out_file, frames, fps=fps)

    return {
        "episodes": episodes,
        "success_rate": float(np.mean(successes)),
        "success_std": float(np.std(successes)),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_ep_length": float(np.mean(lengths)),
        "mean_final_goal_dist": float(np.mean(final_dists)),
        "mean_action_jerk": float(np.mean(jerks)),
    }


def run_robustness_suite(
    policy: Any,
    env_id: str,
    policy_label: str,
    episodes: int = 30,
    seed: int = 123,
    use_images: bool = False,
    image_size: int = 84,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run standardized OOD robustness sweeps (obs noise, mass, friction, action noise)."""
    sweeps_spec: dict[str, tuple[str, list[float]]] = {
        "obs_noise_std": ("obs_noise_std", [0.0, 0.005, 0.01, 0.02, 0.04]),
        "mass_scale": ("mass_scale", [0.5, 1.0, 2.0, 4.0]),
        "friction_scale": ("friction_scale", [0.4, 0.7, 1.0, 1.5, 2.0]),
        "action_noise_std": ("action_noise_std", [0.0, 0.05, 0.1, 0.2]),
    }

    nominal = evaluate_policy(
        policy=policy,
        env_id=env_id,
        episodes=episodes,
        seed=seed,
        use_images=use_images,
        image_size=image_size,
        policy_label=policy_label,
    )

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for sweep_name, (kwarg_name, levels) in sweeps_spec.items():
        entries = []
        for level in levels:
            metrics = evaluate_policy(
                policy=policy,
                env_id=env_id,
                episodes=episodes,
                seed=seed,
                use_images=use_images,
                image_size=image_size,
                policy_label=policy_label,
                **{kwarg_name: level},
            )
            entries.append({"level": level, **metrics})
        sweeps[sweep_name] = entries

    report = {
        "env_id": env_id,
        "policy_label": policy_label,
        "episodes_per_level": episodes,
        "nominal": nominal,
        "sweeps": sweeps,
    }
    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
