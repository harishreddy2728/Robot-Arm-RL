"""Analytical MuJoCo Jacobian IK solver and scripted Fetch manipulation controller.

Provides a classical control baseline that implements SB3's ``predict(obs, deterministic=True)``
interface so it can be benchmarked directly against RL policies in ``evaluate.py`` and
``robustness.py``.
"""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


def solve_jacobian_ik_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_name: str,
    target_pos: np.ndarray,
    damping: float = 1e-2,
    max_dq: float = 0.25,
) -> np.ndarray:
    """Compute a damped least-squares (Levenberg-Marquardt) Jacobian IK joint delta.

    Uses ``mujoco.mj_jacSite`` to map Cartesian end-effector position error
    ``e = target_pos - site_xpos`` into generalized velocity coordinates ``dq``.
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise ValueError(f"MuJoCo site '{site_name}' not found in model.")

    current_pos = data.site_xpos[site_id].copy()
    err = np.asarray(target_pos, dtype=np.float64) - current_pos

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    # Damped pseudoinverse: dq = J^T (J J^T + lambda^2 I)^(-1) e
    jjt = jacp @ jacp.T + (damping ** 2) * np.eye(3, dtype=np.float64)
    dq = jacp.T @ np.linalg.solve(jjt, err)

    norm = float(np.linalg.norm(dq))
    if norm > max_dq > 0.0:
        dq = dq * (max_dq / norm)
    return dq


class FetchIKController:
    """Closed-loop Cartesian & FSM controller baseline for Fetch environments.

    Supports ``FetchReach``, ``FetchPush``, ``FetchPickAndPlace``, and ``FetchSlide``.
    Implements ``predict(obs, deterministic=True) -> (action, None)`` matching SB3 policies.
    """

    def __init__(self, env_id: str = "FetchPickAndPlace-v4", kp: float = 12.0):
        self.env_id = env_id
        self.kp = float(kp)
        self._task = self._infer_task(env_id)
        self._grasped_steps = 0

    @staticmethod
    def _infer_task(env_id: str) -> str:
        lower = env_id.lower()
        if "reach" in lower:
            return "reach"
        if "push" in lower:
            return "push"
        if "slide" in lower:
            return "slide"
        return "pick_and_place"

    def reset(self) -> None:
        self._grasped_steps = 0

    def _predict_single(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        vec = np.asarray(obs["observation"], dtype=np.float64)
        desired_goal = np.asarray(obs["desired_goal"], dtype=np.float64)
        grip_pos = vec[0:3]

        if self._task == "reach" or vec.shape[0] < 11:
            delta = np.clip((desired_goal - grip_pos) * self.kp, -1.0, 1.0)
            return np.array([delta[0], delta[1], delta[2], 0.0], dtype=np.float32)

        obj_pos = vec[3:6]
        finger_state = vec[9:11]
        finger_width = float(np.sum(finger_state))

        if self._task in ("push", "slide"):
            return self._push_or_slide_action(grip_pos, obj_pos, desired_goal)

        return self._pick_and_place_action(grip_pos, obj_pos, desired_goal, finger_width)

    def _push_or_slide_action(
        self,
        grip_pos: np.ndarray,
        obj_pos: np.ndarray,
        desired_goal: np.ndarray,
    ) -> np.ndarray:
        obj_to_goal = desired_goal[:2] - obj_pos[:2]
        dist_goal = float(np.linalg.norm(obj_to_goal))
        stop_tol = 0.030 if self._task == "push" else 0.045
        if dist_goal < stop_tol:
            # Target reached: halt push so cube momentum doesn't overshoot off the table
            return np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)

        push_dir = obj_to_goal / dist_goal
        behind_dist = 0.065
        behind_xy = obj_pos[:2] - behind_dist * push_dir
        behind_pos = np.array([behind_xy[0], behind_xy[1], obj_pos[2]], dtype=np.float64)

        # Signed distance along push_dir from gripper to object, and perpendicular lateral error
        grip_to_obj = obj_pos[:2] - grip_pos[:2]
        alignment = float(np.dot(grip_to_obj, push_dir))
        lateral_vec = grip_to_obj - alignment * push_dir
        lateral_err = float(np.linalg.norm(lateral_vec))
        xy_behind_err = float(np.linalg.norm(grip_pos[:2] - behind_xy))

        if alignment < 0.01:
            # Gripper is in front of or beside the object: hop over to behind_xy
            if xy_behind_err > 0.03:
                target = np.array([behind_xy[0], behind_xy[1], obj_pos[2] + 0.07], dtype=np.float64)
            else:
                target = behind_pos
            gain = self.kp * 1.4
        elif lateral_err > 0.032 or grip_pos[2] > obj_pos[2] + 0.025:
            # Already behind object: slide/descend smoothly behind it without hopping
            target = behind_pos
            gain = self.kp * 1.3
        else:
            # Aligned behind object at table height: taper push speed as cube nears goal
            if self._task == "push":
                push_step = min(0.045, max(0.012, 0.35 * dist_goal))
                gain = self.kp * (0.7 if dist_goal < 0.08 else 1.1)
            else:
                push_step = 0.12
                gain = self.kp * 1.8
            target = np.array(
                [
                    obj_pos[0] + push_step * push_dir[0] + 0.4 * lateral_vec[0],
                    obj_pos[1] + push_step * push_dir[1] + 0.4 * lateral_vec[1],
                    obj_pos[2] - 0.002,
                ],
                dtype=np.float64,
            )

        delta = np.clip((target - grip_pos) * gain, -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], -1.0], dtype=np.float32)

    def _pick_and_place_action(
        self,
        grip_pos: np.ndarray,
        obj_pos: np.ndarray,
        desired_goal: np.ndarray,
        finger_width: float,
    ) -> np.ndarray:
        xy_obj_err = float(np.linalg.norm(grip_pos[:2] - obj_pos[:2]))
        xyz_obj_err = float(np.linalg.norm(grip_pos - obj_pos))
        obj_goal_err = float(np.linalg.norm(obj_pos - desired_goal))

        # Already solved: hold steady with closed gripper
        if obj_goal_err < 0.025 and xyz_obj_err < 0.03:
            delta = np.clip((desired_goal - grip_pos) * self.kp, -1.0, 1.0)
            return np.array([delta[0], delta[1], delta[2], -1.0], dtype=np.float32)

        # Grasp established once gripper sits at object and fingers close
        is_at_object = xyz_obj_err < 0.028
        fingers_closed = finger_width < 0.068
        if is_at_object and fingers_closed:
            self._grasped_steps += 1
        elif xyz_obj_err > 0.05:
            self._grasped_steps = 0

        if self._grasped_steps >= 2:
            # Transport phase: lift slightly first if object is still on table & goal is distant
            if np.linalg.norm(obj_pos[:2] - desired_goal[:2]) > 0.06 and obj_pos[2] < 0.46:
                target = np.array([grip_pos[0], grip_pos[1], 0.50], dtype=np.float64)
            else:
                target = desired_goal
            delta = np.clip((target - grip_pos) * self.kp, -1.0, 1.0)
            return np.array([delta[0], delta[1], delta[2], -1.0], dtype=np.float32)

        # Pre-grasp / descend / close phases
        if xy_obj_err > 0.015:
            # Hover above object with open fingers
            target = obj_pos + np.array([0.0, 0.0, 0.075], dtype=np.float64)
            gripper_cmd = 1.0
        elif xyz_obj_err > 0.018:
            # Descend straight onto object center with open fingers
            target = obj_pos + np.array([0.0, 0.0, 0.002], dtype=np.float64)
            gripper_cmd = 1.0
        else:
            # Close gripper around object
            target = obj_pos
            gripper_cmd = -1.0

        delta = np.clip((target - grip_pos) * self.kp, -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], gripper_cmd], dtype=np.float32)

    def predict(
        self,
        observation: dict[str, np.ndarray],
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        """SB3-compatible action prediction for single or batched Dict observations."""
        obs_vec = np.asarray(observation["observation"])
        if obs_vec.ndim == 1:
            return self._predict_single(observation), None

        # Batched observation from VecEnv
        batch_size = obs_vec.shape[0]
        actions = []
        for i in range(batch_size):
            single = {k: v[i] for k, v in observation.items()}
            actions.append(self._predict_single(single))
        return np.stack(actions, axis=0), None
