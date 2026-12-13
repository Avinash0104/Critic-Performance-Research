"""The critic of v1 and v2 (QNetwork, unchanged) and the InFeR heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim=256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def features(self, obs: torch.Tensor, action: torch.Tensor, activations: list | None = None) -> torch.Tensor:
        h = torch.cat([obs, action], dim=-1)
        for layer in self.trunk:
            h = F.relu(layer(h))
            if activations is not None:
                activations.append(h)
        return h

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(obs, action))


def make_heads(hidden_dim: int, k: int, seed: int) -> nn.Linear:
    """InFeR's k auxiliary linear heads, as one layer with k outputs."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Linear(hidden_dim, k)


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data = (1 - tau) * tp.data + tau * sp.data
