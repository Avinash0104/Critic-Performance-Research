"""The critic of v1 and v2 (QNetwork, unchanged)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):

    out_scale = 1.0  # only `small_weights` changes this

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim=256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def features(self, obs: torch.Tensor, action: torch.Tensor, activations: list | None = None):
        h = torch.cat([obs, action], dim=-1)
        for layer in self.trunk:
            h = F.relu(layer(h))
            if activations is not None:
                activations.append(h)
        return h

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        return self.out_scale * self.head(self.features(obs, action))


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data = (1 - tau) * tp.data + tau * sp.data
