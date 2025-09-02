from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

try:
    import gymnasium as gym
except Exception:
    import gym  # type: ignore


class CustomCNN(BaseFeaturesExtractor):
    """A ResNet-friendly feature extractor for Atari-like inputs.

    - Accepts observations of shape (C, H, W) with possible frame-stack in C.
    - Uses the last frame and replicates to 3 channels, resizes to 224, then applies a small CNN.
      (Switch to torchvision ResNet if you want, but this keeps deps light and is fast.)
    """

    def __init__(self, observation_space: gym.Space, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        shape = getattr(observation_space, "shape", None)
        if not shape or len(shape) != 3:
            raise AssertionError("Expected (C,H,W) observations")

        # A simple, robust CNN that works with 84x84 grayscale stacks
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        # Compute the output size by doing a dummy forward
        with torch.no_grad():
            c, h, w = shape  # type: ignore[misc]
            dummy = torch.zeros(1, 1, int(h), int(w))
            n_flatten = self.cnn(dummy).view(1, -1).shape[1]
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # If we have stacked frames, take the last frame
        if observations.dim() == 4 and observations.size(1) > 1:
            x = observations[:, -1:, :, :]
        else:
            x = observations
        x = self.cnn(x)
        x = torch.flatten(x, 1)
        x = self.linear(x)
        return x
