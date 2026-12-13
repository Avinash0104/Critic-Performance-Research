"""Part B edits B1-B4 and their checks (section 9), and the output-layer reset (section 8)."""
from __future__ import annotations

import copy

import torch

from data import Data, new_critic
from measures import basic_measures, srank_of_layer2
from networks import QNetwork

EDITS = ("B1", "B2", "B3", "B4")
TARGETS = {"B1": ["feat1", "feat2"], "B2": ["std_q"], "B3": ["srank2"], "B4": ["norm_out"]}
CHECKED = ("feat1", "feat2", "std_q", "srank2", "norm_out")


@torch.no_grad()
def head_reset(q: QNetwork, data: Data, cfg: dict, seed: int) -> QNetwork:
    """Hidden layers as trained, output layer from new critic 3000 + seed."""
    out = copy.deepcopy(q)
    out.head.load_state_dict(new_critic(data, cfg, cfg["localize"]["head_seed_offset"] + seed).head.state_dict())
    return out


@torch.no_grad()
def apply_edit(name: str, q: QNetwork, levels: dict, obs: torch.Tensor, actions: torch.Tensor,
               cfg: dict) -> tuple[QNetwork, dict]:
    """The edited copy of `q`, and the factors used. `levels` are A1's at its worst checkpoint."""
    out = copy.deepcopy(q)
    l1, l2 = out.trunk
    now = basic_measures(q, obs, actions, cfg)
    if name == "B1":
        a = levels["feat1"] / now["feat1"]
        ab = levels["feat2"] / now["feat2"]  # = a * bs
        l1.weight.mul_(a)
        l1.bias.mul_(a)
        l2.weight.mul_(ab / a)
        l2.bias.mul_(ab)
        out.head.weight.mul_(1 / ab)
        return out, {"a": a, "b_s": ab / a}
    if name == "B2":
        k = levels["std_q"] / now["std_q"]
        out.head.weight.mul_(k)
        out.head.bias.mul_(k)
        return out, {"k": k}
    if name == "B3":
        u, s, vt = torch.linalg.svd(l2.weight)
        full = l2.weight.norm()
        # The largest rank whose SRank is at or below the level: the closest to the level.
        for r in range(len(s), 0, -1):
            w = (u[:, :r] * s[:r]) @ vt[:r]
            l2.weight.copy_(w * (full / w.norm()))
            if srank_of_layer2(out, obs, actions, cfg["measure"]["srank_eps"]) <= levels["srank2"]:
                break
        return out, {"r": r}
    if name == "B4":
        w2 = out.head.weight.norm().item()
        bias = out.head.bias.norm().item()
        c = max(levels["norm_out"] ** 2 - bias ** 2, 0.0) ** 0.5 / w2
        l2.weight.mul_(1 / c)
        l2.bias.mul_(1 / c)
        out.head.weight.mul_(c)
        return out, {"c": c}
    raise ValueError(name)


@torch.no_grad()
def check_edit(name: str, q: QNetwork, edited: QNetwork, levels: dict, obs: torch.Tensor,
               actions: torch.Tensor, cfg: dict) -> dict:
    """Section 9's edit checks. `carried_out` is False if any of them fails."""
    rules = cfg["rules"]
    before = basic_measures(q, obs, actions, cfg)
    after = basic_measures(edited, obs, actions, cfg)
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
    if name in ("B1", "B4") and difference >= 1e-5:
        failed.append(f"outputs changed by {difference:.2g}")
    return {"carried_out": not failed, "failed": failed, "output_difference": difference}
