"""Tests for MultiModalGoalExtractor on state-only and vision+state Dict spaces."""
import numpy as np
import torch
from gymnasium import spaces

from robot_arm_rl.networks import MultiModalGoalExtractor


def test_extractor_vector_only():
    obs_space = spaces.Dict(
        {
            "observation": spaces.Box(-np.inf, np.inf, shape=(25,), dtype=np.float32),
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
        }
    )
    extractor = MultiModalGoalExtractor(obs_space, features_dim=128)
    batch = {k: torch.zeros((4, *sp.shape), dtype=torch.float32) for k, sp in obs_space.spaces.items()}
    out = extractor(batch)
    assert out.shape == (4, 128)


def test_extractor_vision_and_state():
    obs_space = spaces.Dict(
        {
            "image": spaces.Box(0, 255, shape=(3, 84, 84), dtype=np.uint8),
            "observation": spaces.Box(-np.inf, np.inf, shape=(10,), dtype=np.float32),
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
        }
    )
    extractor = MultiModalGoalExtractor(obs_space, features_dim=256)
    batch = {
        "image": torch.randint(0, 256, (2, 3, 84, 84), dtype=torch.uint8),
        "observation": torch.randn((2, 10), dtype=torch.float32),
        "achieved_goal": torch.randn((2, 3), dtype=torch.float32),
        "desired_goal": torch.randn((2, 3), dtype=torch.float32),
    }
    out = extractor(batch)
    assert out.shape == (2, 256)
