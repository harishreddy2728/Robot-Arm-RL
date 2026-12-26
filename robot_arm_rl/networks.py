"""Custom PyTorch feature extractors for multi-modal Fetch RL policies."""
from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MultiModalGoalExtractor(BaseFeaturesExtractor):
    """Fuses RGB camera observations (CNN) with proprioceptive and goal vectors (MLP).

    Automatically supports Dict spaces with or without an ``image`` key, making it
    drop-in compatible with both state-based and vision-augmented Fetch configs.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int = 256,
        cnn_dim: int = 128,
        state_dim: int = 128,
    ) -> None:
        super().__init__(observation_space, features_dim)

        self.has_image = "image" in observation_space.spaces
        self.vector_keys = sorted(k for k in observation_space.spaces.keys() if k != "image")

        total_vec_dim = 0
        for key in self.vector_keys:
            space = observation_space.spaces[key]
            total_vec_dim += int(gym.spaces.utils.flatdim(space))

        fusion_in_dim = 0

        if self.has_image:
            img_space = observation_space.spaces["image"]
            n_input_channels = img_space.shape[0]
            self.cnn = nn.Sequential(
                nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
                nn.ReLU(),
                nn.Flatten(),
            )
            with torch.no_grad():
                sample = torch.as_tensor(img_space.sample()[None]).float() / 255.0
                n_flatten = self.cnn(sample).shape[1]

            self.cnn_head = nn.Sequential(
                nn.Linear(n_flatten, cnn_dim),
                nn.LayerNorm(cnn_dim),
                nn.ReLU(),
            )
            fusion_in_dim += cnn_dim
        else:
            self.cnn = None
            self.cnn_head = None

        if total_vec_dim > 0:
            self.state_mlp = nn.Sequential(
                nn.Linear(total_vec_dim, state_dim),
                nn.LayerNorm(state_dim),
                nn.ReLU(),
            )
            fusion_in_dim += state_dim
        else:
            self.state_mlp = None

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        embeddings = []

        if self.has_image and self.cnn is not None and self.cnn_head is not None:
            img = observations["image"].float()
            if img.max() > 1.0:
                img = img / 255.0
            embeddings.append(self.cnn_head(self.cnn(img)))

        if self.state_mlp is not None and self.vector_keys:
            vec_parts = [torch.flatten(observations[k].float(), start_dim=1) for k in self.vector_keys]
            vec = torch.cat(vec_parts, dim=1)
            embeddings.append(self.state_mlp(vec))

        fused = torch.cat(embeddings, dim=1) if len(embeddings) > 1 else embeddings[0]
        return self.fusion(fused)
