"""Custom lightweight hybrid CNN+MLP feature extractor for Celeste Classic."""

from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class RelesteFeaturesExtractor(BaseFeaturesExtractor):
    """Combines a compact spatial CNN over the (6, 16, 16) semantic room grid
    with an MLP over the (24,) player kinematics vector.

    Designed for high throughput on both AMD ROCm and NVIDIA Colab GPUs.
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim=features_dim)

        grid_shape = observation_space["grid"].shape  # (6, 16, 16)
        vec_dim = observation_space["vec"].shape[0]  # 24

        self.cnn = nn.Sequential(
            nn.Conv2d(grid_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # -> (64, 8, 8)
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # -> (64, 4, 4)
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 160),
            nn.ReLU(inplace=True),
        )

        self.vec_mlp = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Linear(160 + 64, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        grid_feat = self.cnn(observations["grid"])
        vec_feat = self.vec_mlp(observations["vec"])
        return self.fusion(torch.cat([grid_feat, vec_feat], dim=1))
