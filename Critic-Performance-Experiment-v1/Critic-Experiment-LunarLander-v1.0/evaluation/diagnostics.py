from __future__ import annotations
import torch

from algorithms.networks import QNetwork

@torch.no_grad()
def layer_activation_stats(activations: torch.Tensor, tau: float):
    """Shows how many units in a hidden layer are active, dead, always on or dormant."""
    fau = (activations > 0).float().mean().item()

    fire_rate = (activations > 0).float().mean(dim=0)
    dead_fraction = (fire_rate == 0).float().mean().item()  # dead means never active on any input
    linearized_fraction = (fire_rate == 1).float().mean().item()  # linearized means active on every input, so it acts as a linear unit

    magnitude = activations.abs().mean(dim=0)
    mean_magnitude = magnitude.mean().clamp_min(1e-12)
    normalized = magnitude / mean_magnitude
    dormant_ratio = (normalized <= tau).float().mean().item()  # dormant means average activity is at most tau times the layer average

    return {
        "fau": fau,
        "dormant_ratio": dormant_ratio,
        "dead_fraction": dead_fraction,
        "linearized_fraction": linearized_fraction,
    }


@torch.no_grad()
def per_layer_activation_diagnostics(q_network: QNetwork, states: torch.Tensor, actions: torch.Tensor, tau: float = 0.1):
    """Checks every hidden layer for units that have died, to see if they have linear or stopped contributing."""
    activations: list[torch.Tensor] = []
    q_network.features(states, actions, activations=activations)
    per_layer = [layer_activation_stats(a, tau) for a in activations]
    keys = per_layer[0].keys()
    mean = {k: sum(layer[k] for layer in per_layer) / len(per_layer) for k in keys}
    return {"per_layer": per_layer, "mean": mean}


@torch.no_grad()
def effective_rank(q_network: QNetwork, states: torch.Tensor, actions: torch.Tensor, eps: float = 0.01):
    """Measures how many directions the last hidden layer's features use (SRank) to detect rank collapse."""
    activations: list[torch.Tensor] = []
    q_network.features(states, actions, activations=activations)
    feats = activations[-1]
    singular_values = torch.linalg.svdvals(feats)
    total = singular_values.sum()
    if total <= 0:
        return 0
    cumulative = torch.cumsum(singular_values, dim=0)
    threshold = (1 - eps) * total  # SRank is the fewest singular values that hold 1 - eps of the total
    k = int(torch.searchsorted(cumulative, threshold).item()) + 1
    return min(k, singular_values.numel())


@torch.no_grad()
def weight_norm(q_network: QNetwork):
    """Measures the total size of the critic's weights to see whether they grow with training."""
    total = 0.0
    for layer in q_network.trunk:
        total += layer.weight.pow(2).sum().item()
        total += layer.bias.pow(2).sum().item()
    total += q_network.head.weight.pow(2).sum().item()
    total += q_network.head.bias.pow(2).sum().item()
    return total ** 0.5
