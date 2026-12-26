"""Tests for MuJoCo Jacobian IK solver and FetchIKController analytical baseline."""
import gymnasium as gym
import gymnasium_robotics
import numpy as np

from robot_arm_rl.baselines import FetchIKController, solve_jacobian_ik_step
from robot_arm_rl.robustness import evaluate_policy

gym.register_envs(gymnasium_robotics)


def test_jacobian_ik_step_shape_and_norm():
    env = gym.make("FetchReach-v4")
    env.reset(seed=0)
    u = env.unwrapped
    target = u.data.site("robot0:grip").xpos + np.array([0.05, -0.03, 0.02])
    dq = solve_jacobian_ik_step(u.model, u.data, "robot0:grip", target, max_dq=0.15)
    assert dq.shape == (u.model.nv,)
    assert np.linalg.norm(dq) <= 0.15 + 1e-6
    env.close()


def test_ik_controller_solves_reach_and_pick_and_place():
    reach_metrics = evaluate_policy(FetchIKController("FetchReach-v4"), "FetchReach-v4", episodes=10, seed=0)
    assert reach_metrics["success_rate"] >= 0.9

    pick_metrics = evaluate_policy(
        FetchIKController("FetchPickAndPlace-v4"), "FetchPickAndPlace-v4", episodes=10, seed=0
    )
    assert pick_metrics["success_rate"] >= 0.8

    push_metrics = evaluate_policy(FetchIKController("FetchPush-v4"), "FetchPush-v4", episodes=10, seed=0)
    assert push_metrics["success_rate"] >= 0.5
