"""The changes made to critics include the new output layer, small weights and large weights on trained ones, and large features,
predictions or output weights on new ones. It also checks whether each change worked as intended."""
from __future__ import annotations

import copy

import torch

from data import Data, new_critic
from measures import basic_measures
from networks import QNetwork

EDITS = ("big_features", "big_predictions", "big_output_weights")
TARGETS = {"big_features": ["feat1", "feat2"], "big_predictions": ["std_q"], "big_output_weights": ["norm_out"]}
CHECKED = ("feat1", "feat2", "std_q", "norm_out")


@torch.no_grad()
def new_output_layer(q: QNetwork, data: Data, cfg: dict, seed: int):
    """Hidden layers as trained, output layer from new critic 3000 + seed."""
    out = copy.deepcopy(q)
    out.head.load_state_dict(new_critic(data, cfg, cfg["localize"]["head_seed_offset"] + seed).head.state_dict())
    return out


@torch.no_grad()
def small_weights(q: QNetwork, data: Data, cfg: dict, seed: int):
    """Output layer divided by k, output multiplied by k."""
    fresh = new_critic(data, cfg, cfg["localize"]["head_seed_offset"] + seed)
    k = (q.head.weight.norm() / fresh.head.weight.norm()).item()
    out = copy.deepcopy(q)
    # dividing the head by k and multiplying the output by k leaves the predictions unchanged
    out.head.weight.div_(k)
    out.head.bias.div_(k)
    out.out_scale = k
    return out


@torch.no_grad()
def large_weights(q: QNetwork, data: Data, cfg: dict, seed: int, obs: torch.Tensor,
                  actions: torch.Tensor):
    """Builds output weights of the trained size in the directions where the features vary least."""
    number = cfg["localize"]["head_seed_offset"] + seed
    features = q.features(obs, actions).double()
    live = (features > 0).any(dim=0)
    directions = torch.linalg.svd(features[:, live], full_matrices=False).Vh  # most to least variation
    # trained-sized weights placed where the features vary least, so the predictions stay small
    low = directions[int(len(directions) * (1.0 - cfg["localize"]["low_share"])):]
    g = torch.Generator().manual_seed(number)
    w = torch.zeros(features.shape[1], dtype=torch.float64)
    w[live] = low.T @ torch.randn(len(low), generator=g, dtype=torch.float64)
    w *= q.head.weight.double().norm() / w.norm()
    out = copy.deepcopy(q)
    out.head.weight.copy_(w.float().unsqueeze(0))
    out.head.bias.copy_(new_critic(data, cfg, number).head.bias)
    return out


@torch.no_grad()
def check_version(name: str, q: QNetwork, changed: QNetwork, cfg: dict, obs: torch.Tensor,
                  actions: torch.Tensor):
    """Checks that a changed copy did what it was meant to."""
    rules = cfg["localize"]
    old, new = q(obs, actions), changed(obs, actions)
    difference = ((new - old).abs().max() / old.abs().max()).item()
    spread = (new.std() / old.std()).item()
    weight = (changed.head.weight.norm() / q.head.weight.norm()).item()
    failed = []
    if name == "small_weights" and difference >= rules["same_output_tol"]:
        failed.append(f"outputs changed by {difference:.2g}")
    if name == "large_weights":
        if abs(weight - 1.0) > rules["weight_tol"]:
            failed.append(f"weight size is {weight:.1%} of the trained critic's")
        if spread > rules["max_spread"]:
            failed.append(f"spread of predictions is {spread:.1%} of the trained critic's")
    return {"carried_out": not failed, "failed": failed, "output_difference": difference,
            "spread_share": spread, "weight_share": weight}


@torch.no_grad()
def apply_edit(name: str, q: QNetwork, levels: dict, obs: torch.Tensor, actions: torch.Tensor):
    """Applies one edit to a copy of a new critic, using plain training's levels at its worst checkpoint."""
    out = copy.deepcopy(q)
    l1, l2 = out.trunk
    now = basic_measures(q, obs, actions)
    if name == "big_features":
        # the layers are scaled by a, ab/a and 1/ab, so the outputs stay the same because ReLU scales with its input
        a = levels["feat1"] / now["feat1"]
        ab = levels["feat2"] / now["feat2"]
        l1.weight.mul_(a)
        l1.bias.mul_(a)
        l2.weight.mul_(ab / a)
        l2.bias.mul_(ab)
        out.head.weight.mul_(1 / ab)
        return out, {"a": a, "b_s": ab / a}
    if name == "big_predictions":
        k = levels["std_q"] / now["std_q"]
        out.head.weight.mul_(k)
        out.head.bias.mul_(k)
        return out, {"k": k}
    if name == "big_output_weights":
        w2 = out.head.weight.norm().item()
        bias = out.head.bias.norm().item()
        # move scale from the hidden layer into the output weights, outputs unchanged
        c = max(levels["norm_out"] ** 2 - bias ** 2, 0.0) ** 0.5 / w2
        l2.weight.mul_(1 / c)
        l2.bias.mul_(1 / c)
        out.head.weight.mul_(c)
        return out, {"c": c}
    raise ValueError(name)


@torch.no_grad()
def check_edit(name: str, q: QNetwork, edited: QNetwork, levels: dict, obs: torch.Tensor,
               actions: torch.Tensor, cfg: dict):
    """Checks that an edit changed what it targeted and little else."""
    # a good edit moves its target to the trained level and leaves the other measures nearly unchanged
    rules = cfg["rules"]
    before = basic_measures(q, obs, actions)
    after = basic_measures(edited, obs, actions)
    failed = []
    for key in TARGETS[name]:
        if abs(after[key] - levels[key]) > rules["edit_target_tol"] * abs(levels[key]):
            failed.append(f"target {key}: {after[key]:.4g}, wanted {levels[key]:.4g}")
    for key in CHECKED:
        if key in TARGETS[name] or key in rules["edit_exempt"].get(name, []):
            continue
        if abs(after[key] - before[key]) > rules["edit_other_tol"] * abs(before[key]):
            failed.append(f"other {key}: {before[key]:.4g} -> {after[key]:.4g}")
    old, new = q(obs, actions), edited(obs, actions)
    difference = ((new - old).abs().max() / old.abs().max()).item()
    if name in ("big_features", "big_output_weights") and difference >= 1e-5:
        failed.append(f"outputs changed by {difference:.2g}")
    return {"carried_out": not failed, "failed": failed, "output_difference": difference}
