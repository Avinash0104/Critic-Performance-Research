"""The diagnostics of a critic are dead, dormant and linearized units, layer growth and SRank (effective rank).
They are measured before the learning test and checked for whether they follow the score."""
from __future__ import annotations

import torch

from networks import QNetwork


@torch.no_grad()
def layer_activation_stats(activations: torch.Tensor, tau: float):
    """Activation statistics for one hidden layer."""
    fau = (activations > 0).float().mean().item()

    fire_rate = (activations > 0).float().mean(dim=0)
    dead_fraction = (fire_rate == 0).float().mean().item()
    linearized_fraction = (fire_rate == 1).float().mean().item()

    magnitude = activations.abs().mean(dim=0)
    mean_magnitude = magnitude.mean().clamp_min(1e-12)
    normalized = magnitude / mean_magnitude
    dormant_ratio = (normalized <= tau).float().mean().item()

    return {
        "fau": fau,
        "dormant_ratio": dormant_ratio,
        "dead_fraction": dead_fraction,
        "linearized_fraction": linearized_fraction,
    }


@torch.no_grad()
def per_layer_activation_diagnostics(q_network: QNetwork, states: torch.Tensor, actions: torch.Tensor, tau: float = 0.1):
    """Activation metrics for every hidden layer, and their mean."""
    activations: list[torch.Tensor] = []
    q_network.features(states, actions, activations=activations)
    per_layer = [layer_activation_stats(a, tau) for a in activations]
    keys = per_layer[0].keys()
    mean = {k: sum(layer[k] for layer in per_layer) / len(per_layer) for k in keys}
    return {"per_layer": per_layer, "mean": mean}


@torch.no_grad()
def effective_rank(q_network: QNetwork, states: torch.Tensor, actions: torch.Tensor, eps: float = 0.01):
    """Computes SRank of the last hidden layer's features."""
    activations: list[torch.Tensor] = []
    q_network.features(states, actions, activations=activations)
    feats = activations[-1]
    singular_values = torch.linalg.svdvals(feats)
    total = singular_values.sum()
    if total <= 0:
        return 0
    cumulative = torch.cumsum(singular_values, dim=0)
    threshold = (1 - eps) * total
    k = int(torch.searchsorted(cumulative, threshold).item()) + 1
    return min(k, singular_values.numel())


@torch.no_grad()
def weight_norm(q_network: QNetwork):
    total = 0.0
    for layer in q_network.trunk:
        total += layer.weight.pow(2).sum().item()
        total += layer.bias.pow(2).sum().item()
    total += q_network.head.weight.pow(2).sum().item()
    total += q_network.head.bias.pow(2).sum().item()
    return total ** 0.5



@torch.no_grad()
def unit_masks(q_network: QNetwork, states: torch.Tensor, actions: torch.Tensor, tau: float = 0.1):
    """Marks the dead, dormant and linearized units in each hidden layer."""
    activations: list[torch.Tensor] = []
    q_network.features(states, actions, activations=activations)
    masks = []
    for a in activations:
        fire_rate = (a > 0).float().mean(dim=0)
        magnitude = a.abs().mean(dim=0)
        masks.append({
            "dead": fire_rate == 0,
            "dormant": magnitude / magnitude.mean().clamp_min(1e-12) <= tau,
            "linearized": fire_rate == 1,
        })
    return masks


@torch.no_grad()
def layer_sizes(q_network: QNetwork):
    """Weight matrix size of each layer (no biases)."""
    return [layer.weight.norm().item() for layer in (*q_network.trunk, q_network.head)]


def reference_sizes(new_critics: list[QNetwork]):
    """Average layer sizes of new critics."""
    sizes = torch.tensor([layer_sizes(q) for q in new_critics], dtype=torch.float64)
    return sizes.mean(dim=0).tolist()


def layer_growth(q_network: QNetwork, reference: list[float]):
    # size of each layer relative to the average size in new critics
    return [size / ref for size, ref in zip(layer_sizes(q_network), reference)]


@torch.no_grad()
def all_diagnostics(q_network: QNetwork, states: torch.Tensor, actions: torch.Tensor,
                    reference: list[float], tau: float = 0.1, eps: float = 0.01):
    """Computes every diagnostic for a critic."""
    activation = per_layer_activation_diagnostics(q_network, states, actions, tau)
    row = {}
    for key, name in (("dead_fraction", "dead"), ("dormant_ratio", "dormant"),
                      ("fau", "fau"), ("linearized_fraction", "linearized")):
        row[name] = activation["mean"][key]
        for i, layer in enumerate(activation["per_layer"], start=1):
            row[f"{name}_l{i}"] = layer[key]

    growth = layer_growth(q_network, reference)
    row["unevenness"] = max(growth) / min(growth)  # 1 means the layers grew equally
    for i, g in enumerate(growth, start=1):
        row[f"growth_l{i}"] = g

    row["weight_norm"] = weight_norm(q_network)
    row["srank"] = effective_rank(q_network, states, actions, eps)
    row["output_mean"] = q_network(states, actions).mean().item()
    return row
