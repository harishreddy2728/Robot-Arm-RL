"""Custom Gymnasium wrappers for Fetch robotic manipulation."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image


class ActionSmoothingWrapper(gym.Wrapper):
    """Exponential moving average smoothing on Cartesian EE deltas with optional jerk penalty."""

    def __init__(self, env: gym.Env, smoothing: float = 0.2, smoothness_penalty: float = 0.0):
        super().__init__(env)
        if not (0.0 <= smoothing < 1.0):
            raise ValueError(f"smoothing must be in [0.0, 1.0), got {smoothing}")
        self.smoothing = float(smoothing)
        self.smoothness_penalty = float(smoothness_penalty)
        self._prev_action: np.ndarray | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        return obs, info

    def step(self, action: np.ndarray):
        raw = np.asarray(action, dtype=np.float32)
        if self._prev_action is None:
            self._prev_action = np.zeros_like(raw)

        # Smooth Cartesian delta commands (indices 0:3); keep gripper finger command crisp
        smoothed = raw.copy()
        if self.smoothing > 0.0 and raw.shape[0] >= 3:
            smoothed[:3] = self.smoothing * self._prev_action[:3] + (1.0 - self.smoothing) * raw[:3]
        low, high = self.action_space.low, self.action_space.high
        smoothed = np.clip(smoothed, low, high)

        jerk = float(np.sum((smoothed - self._prev_action) ** 2))
        self._prev_action = smoothed.copy()

        obs, reward, terminated, truncated, info = self.env.step(smoothed)
        if self.smoothness_penalty > 0.0:
            reward = float(reward) - self.smoothness_penalty * jerk
        info["action_jerk"] = jerk
        return obs, reward, terminated, truncated, info


class RewardShapingWrapper(gym.Wrapper):
    """Curriculum-annealed dense-to-sparse reward shaping preserving ``is_success``."""

    def __init__(
        self,
        env: gym.Env,
        initial_weight: float = 0.35,
        final_weight: float = 0.0,
        grasp_bonus: float = 0.05,
    ):
        super().__init__(env)
        self.initial_weight = float(initial_weight)
        self.final_weight = float(final_weight)
        self.grasp_bonus = float(grasp_bonus)
        self._progress = 0.0

    def set_progress(self, progress: float) -> None:
        self._progress = float(np.clip(progress, 0.0, 1.0))

    @property
    def current_weight(self) -> float:
        return self.initial_weight + self._progress * (self.final_weight - self.initial_weight)

    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: Any):
        return self.env.unwrapped.compute_reward(achieved_goal, desired_goal, info)

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.env.step(action)
        w = self.current_weight
        if w > 0.0 and isinstance(obs, dict) and "achieved_goal" in obs and "desired_goal" in obs:
            ag = np.asarray(obs["achieved_goal"], dtype=np.float32)
            dg = np.asarray(obs["desired_goal"], dtype=np.float32)
            goal_dist = float(np.linalg.norm(ag - dg))
            dense = -goal_dist

            # Encourage reaching/grasping the object before pushing/lifting it
            vec = np.asarray(obs["observation"], dtype=np.float32)
            if getattr(self.env.unwrapped, "has_object", False) and vec.shape[0] >= 11:
                grip_pos = vec[:3]
                obj_pos = vec[3:6]
                reach_dist = float(np.linalg.norm(grip_pos - obj_pos))
                dense -= 0.5 * reach_dist
                if reach_dist < 0.04 and self.grasp_bonus > 0.0:
                    dense += self.grasp_bonus

            reward = (1.0 - w) * float(reward) + w * dense
            info["shaped_weight"] = w
        return obs, reward, terminated, truncated, info


class ObservationNoiseWrapper(gym.ObservationWrapper):
    """Adds reproducible Gaussian sensor noise to proprioceptive/object state vectors."""

    def __init__(self, env: gym.Env, noise_std: float = 0.01, perturb_achieved_goal: bool = False):
        super().__init__(env)
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.noise_std = float(noise_std)
        self.perturb_achieved_goal = bool(perturb_achieved_goal)

    def observation(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.noise_std <= 0.0:
            return observation
        noisy = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in observation.items()}
        obs_vec = noisy["observation"].astype(np.float64)
        obs_vec += self.np_random.normal(0.0, self.noise_std, size=obs_vec.shape)
        space = self.observation_space["observation"]
        noisy["observation"] = np.clip(obs_vec, space.low, space.high).astype(space.dtype)

        if self.perturb_achieved_goal and "achieved_goal" in noisy:
            ag = noisy["achieved_goal"].astype(np.float64)
            ag += self.np_random.normal(0.0, self.noise_std, size=ag.shape)
            ag_space = self.observation_space["achieved_goal"]
            noisy["achieved_goal"] = np.clip(ag, ag_space.low, ag_space.high).astype(ag_space.dtype)
        return noisy


class DomainRandomizationWrapper(gym.Wrapper):
    """Randomizes MuJoCo body masses, contact friction, and joint damping on reset."""

    def __init__(
        self,
        env: gym.Env,
        mass_range: tuple[float, float] = (0.75, 1.5),
        friction_range: tuple[float, float] = (0.7, 1.4),
        damping_range: tuple[float, float] = (0.85, 1.15),
        enabled: bool = True,
    ):
        super().__init__(env)
        self.mass_range = (float(mass_range[0]), float(mass_range[1]))
        self.friction_range = (float(friction_range[0]), float(friction_range[1]))
        self.damping_range = (float(damping_range[0]), float(damping_range[1]))
        self.enabled = bool(enabled)

        model = self.env.unwrapped.model
        self._nominal_mass = model.body_mass.copy()
        self._nominal_friction = model.geom_friction.copy()
        self._nominal_damping = model.dof_damping.copy()

        self._target_body_ids = self._find_body_ids(["object0"])
        self._target_geom_ids = self._find_geom_ids_for_bodies(["table0", "object0"])

    def _find_body_ids(self, names: list[str]) -> list[int]:
        model = self.env.unwrapped.model
        ids = []
        for idx in range(model.nbody):
            if model.body(idx).name in names:
                ids.append(idx)
        return ids

    def _find_geom_ids_for_bodies(self, body_names: list[str]) -> list[int]:
        model = self.env.unwrapped.model
        body_ids = set(self._find_body_ids(body_names))
        return [i for i in range(model.ngeom) if int(model.geom(i).bodyid[0]) in body_ids]

    def set_scales(
        self,
        mass_scale: float | None = None,
        friction_scale: float | None = None,
        damping_scale: float | None = None,
    ) -> None:
        """Deterministically apply explicit physics multipliers (used by robustness evaluation)."""
        model = self.env.unwrapped.model
        self.restore_nominal()
        if mass_scale is not None:
            if self._target_body_ids:
                for bid in self._target_body_ids:
                    model.body_mass[bid] = self._nominal_mass[bid] * mass_scale
            else:
                model.body_mass[:] = self._nominal_mass * mass_scale
        if friction_scale is not None:
            if self._target_geom_ids:
                for gid in self._target_geom_ids:
                    model.geom_friction[gid] = self._nominal_friction[gid] * friction_scale
            else:
                model.geom_friction[:] = self._nominal_friction * friction_scale
        if damping_scale is not None:
            model.dof_damping[:] = self._nominal_damping * damping_scale

    def restore_nominal(self) -> None:
        model = self.env.unwrapped.model
        model.body_mass[:] = self._nominal_mass
        model.geom_friction[:] = self._nominal_friction
        model.dof_damping[:] = self._nominal_damping

    def reset(self, **kwargs):
        if self.enabled:
            mass_scale = float(self.np_random.uniform(*self.mass_range))
            friction_scale = float(self.np_random.uniform(*self.friction_range))
            damping_scale = float(self.np_random.uniform(*self.damping_range))
            self.set_scales(mass_scale=mass_scale, friction_scale=friction_scale, damping_scale=damping_scale)
        else:
            self.restore_nominal()
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def close(self):
        self.restore_nominal()
        return super().close()


class CurriculumDifficultyWrapper(gym.Wrapper):
    """Progressively expands Fetch object and target spawn ranges from easy to full difficulty."""

    def __init__(self, env: gym.Env, min_scale: float = 0.35):
        super().__init__(env)
        if not (0.0 < min_scale <= 1.0):
            raise ValueError(f"min_scale must be in (0.0, 1.0], got {min_scale}")
        self.min_scale = float(min_scale)
        self._progress = 0.0

        u = self.env.unwrapped
        self._has_object = bool(getattr(u, "has_object", False))
        self._nominal_obj_range = getattr(u, "obj_range", None)
        self._nominal_target_range = getattr(u, "target_range", None)

    def set_progress(self, progress: float) -> None:
        self._progress = float(np.clip(progress, 0.0, 1.0))

    @property
    def current_scale(self) -> float:
        return self.min_scale + self._progress * (1.0 - self.min_scale)

    def reset(self, **kwargs):
        u = self.env.unwrapped
        scale = self.current_scale
        if self._nominal_obj_range is not None:
            scaled_obj = self._nominal_obj_range * scale
            # FetchEnv._reset_sim() loops until ||object_xy - initial_gripper_xy|| >= 0.10;
            # keep obj_range >= 0.09 (since sqrt(2)*0.09 > 0.10) when has_object=True.
            if self._has_object:
                scaled_obj = min(self._nominal_obj_range, max(0.09, scaled_obj))
            u.obj_range = scaled_obj
        if self._nominal_target_range is not None:
            u.target_range = self._nominal_target_range * scale
        obs, info = self.env.reset(**kwargs)
        info["curriculum_scale"] = scale
        return obs, info

    def close(self):
        u = self.env.unwrapped
        if self._nominal_obj_range is not None:
            u.obj_range = self._nominal_obj_range
        if self._nominal_target_range is not None:
            u.target_range = self._nominal_target_range
        return super().close()


class MultiModalPixelWrapper(gym.ObservationWrapper):
    """Adds resized CHW uint8 RGB camera observations to a Fetch Dict observation space."""

    def __init__(self, env: gym.Env, image_size: int = 84, camera_name: str | None = "external_camera_0"):
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("MultiModalPixelWrapper requires a Dict observation space.")
        self.image_size = int(image_size)
        self.camera_name = camera_name
        self._renderer = None

        if camera_name is not None:
            import mujoco

            u = self.env.unwrapped
            self._renderer = mujoco.Renderer(u.model, height=self.image_size, width=self.image_size)

        new_spaces = dict(env.observation_space.spaces)
        new_spaces["image"] = spaces.Box(
            low=0,
            high=255,
            shape=(3, self.image_size, self.image_size),
            dtype=np.uint8,
        )
        self.observation_space = spaces.Dict(new_spaces)

    def _capture_rgb(self) -> np.ndarray:
        if self._renderer is not None:
            u = self.env.unwrapped
            self._renderer.update_scene(u.data, camera=self.camera_name)
            return self._renderer.render()
        frame = self.env.render()
        if frame is None:
            raise RuntimeError(
                "env.render() returned None. Create the environment with render_mode='rgb_array' "
                "or pass camera_name to MultiModalPixelWrapper."
            )
        return frame

    def observation(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        frame = self._capture_rgb()
        if frame.shape[0] != self.image_size or frame.shape[1] != self.image_size:
            pil_img = Image.fromarray(frame)
            pil_img = pil_img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            frame = np.asarray(pil_img, dtype=np.uint8)
        chw = np.transpose(frame, (2, 0, 1)).astype(np.uint8)
        out = dict(observation)
        out["image"] = chw
        return out

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        return super().close()
