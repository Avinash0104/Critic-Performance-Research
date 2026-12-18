"""Measures the scale of a critic on the test points: the size of each layer's weights, of the hidden features and of the predictions.
The edits are set to these values and the tracking analysis compares them with the score."""
from __future__ import annotations

import torch

from networks import QNetwork


@torch.no_grad()
def hidden_features(q: QNetwork, obs: torch.Tensor, actions: torch.Tensor):
    out: list[torch.Tensor] = []
    q.features(obs, actions, activations=out)
    return out


@torch.no_grad()
def layer_norms(q: QNetwork):
    """Size of [W, b] of each of the three layers."""
    return [torch.cat([l.weight.flatten(), l.bias]).norm().item() for l in (*q.trunk, q.head)]


@torch.no_grad()
def basic_measures(q: QNetwork, obs: torch.Tensor, actions: torch.Tensor):
    h1, h2 = hidden_features(q, obs, actions)
    values = q(obs, actions)
    norms = layer_norms(q)
    row = {
        "norm_l1": norms[0], "norm_l2": norms[1], "norm_out": norms[2],
        "norm_total": sum(n * n for n in norms) ** 0.5,
        "feat1": h1.norm(dim=1).mean().item(), "feat2": h2.norm(dim=1).mean().item(),  # average size of a hidden feature vector
        "mean_q": values.mean().item(), "std_q": values.std().item(), "mean_abs_q": values.abs().mean().item(),
    }
    return row
