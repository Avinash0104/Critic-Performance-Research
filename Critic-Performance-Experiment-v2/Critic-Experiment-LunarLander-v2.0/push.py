"""Push tests (PLAN.md section 9): change one property of a critic by hand.

    python push.py --env lunarlander                     # uses the worst learners in results/tests/
    python push.py --env lunarlander --worst A.pt B.pt   # or name them

Writes the pushed critics to checkpoints/pushed/<env>/. Test them with
    python test.py --env lunarlander --critics "checkpoints/pushed/lunarlander/*.pt"
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from analyze import load_rows, worst_learners
from data import ENVS, HERE, Data, load_config, load_data
from diagnostics import (effective_rank, layer_growth, per_layer_activation_diagnostics, reference_sizes,
                         unit_masks, weight_norm)
from networks import QNetwork
from train import CHECKPOINTS, checkpoint_path, load_critic, new_critic, random_network

PUSHED = CHECKPOINTS / "pushed"
LAYERS = (0, 1)  # the two hidden layers


# ---- the changes ----

@torch.no_grad()
def switch_off(q: QNetwork, states, actions, targets: list[float], gen: torch.Generator, bias: float) -> QNetwork:
    """Push A: switch off random units until each hidden layer's dead share reaches its target."""
    q = copy.deepcopy(q)
    for layer in LAYERS:  # layer 1 first: it changes what layer 2 receives
        masks = unit_masks(q, states, actions)[layer]
        units = len(masks["dead"])
        need = math.ceil(targets[layer] * units) - int(masks["dead"].sum())
        if need <= 0:
            continue
        # leave linearized units alone, so that only one property changes (unless too few are left)
        free = torch.nonzero(~masks["dead"] & ~masks["linearized"]).flatten()
        if len(free) < need:
            free = torch.nonzero(~masks["dead"]).flatten()
        chosen = free[torch.randperm(len(free), generator=gen)[:need]]
        q.trunk[layer].weight[chosen] = 0.0
        q.trunk[layer].bias[chosen] = bias
    return q


@torch.no_grad()
def before_relu(q: QNetwork, states, actions, layer: int) -> torch.Tensor:
    h = torch.cat([states, actions], dim=-1)
    for i, linear in enumerate(q.trunk):
        z = linear(h)
        if i == layer:
            return z
        h = F.relu(z)
    raise ValueError(layer)


@torch.no_grad()
def make_linear(q: QNetwork, states, actions, all_states, all_actions, targets: list[float],
                gen: torch.Generator, margin: float) -> QNetwork:
    """Push B: raise random units' biases until they are active on all data, up to each layer's target share."""
    q = copy.deepcopy(q)
    for layer in LAYERS:
        masks = unit_masks(q, states, actions)[layer]
        units = len(masks["linearized"])
        need = math.ceil(targets[layer] * units) - int(masks["linearized"].sum())
        if need <= 0:
            continue
        free = torch.nonzero(~masks["linearized"] & ~masks["dead"]).flatten()
        if len(free) < need:
            free = torch.nonzero(~masks["linearized"]).flatten()
        chosen = free[torch.randperm(len(free), generator=gen)[:need]]
        lowest = before_relu(q, all_states, all_actions, layer)[:, chosen].min(dim=0).values
        q.trunk[layer].bias[chosen] += (margin - lowest).clamp_min(0.0)
    return q


@torch.no_grad()
def rescale(q: QNetwork, multipliers: list[float]) -> QNetwork:
    """Push C: weights of the three layers times k1, k2, k3; biases times k1, k1*k2, k1*k2*k3.

    With k1*k2*k3 = 1 the outputs stay the same (ReLU keeps positive scalings).
    """
    q = copy.deepcopy(q)
    so_far = 1.0
    for linear, k in zip((*q.trunk, q.head), multipliers):
        so_far *= k
        linear.weight *= k
        linear.bias *= so_far
    return q


def proportions(growth: list[float]) -> list[float]:
    """Growth with the overall size taken out: the three numbers multiply to 1."""
    mean = math.prod(growth) ** (1.0 / len(growth))
    return [g / mean for g in growth]


@torch.no_grad()
def recycle(q: QNetwork, masks: list[torch.Tensor], data: Data, cfg: dict, seed: int) -> QNetwork:
    """New random incoming weights for the marked units, sized like the kept units; outgoing weights 0."""
    fresh = random_network(data, cfg, seed)
    q = copy.deepcopy(q)
    outgoing = [q.trunk[1], q.head]
    for layer, mask in zip(LAYERS, masks):
        if not mask.any():
            continue
        weight = fresh.trunk[layer].weight[mask].clone()
        bias = fresh.trunk[layer].bias[mask].clone()
        kept = q.trunk[layer].weight[~mask] if (~mask).any() else q.trunk[layer].weight
        k = kept.norm(dim=1).median() / weight.norm(dim=1)
        q.trunk[layer].weight[mask] = weight * k[:, None]
        q.trunk[layer].bias[mask] = bias * k
        outgoing[layer].weight[:, mask] = 0.0
    return q


def random_masks(masks: list[torch.Tensor], gen: torch.Generator) -> list[torch.Tensor]:
    """The control for a removal: as many units per layer, picked at random from all units."""
    out = []
    for mask in masks:
        picked = torch.zeros_like(mask)
        picked[torch.randperm(len(mask), generator=gen)[: int(mask.sum())]] = True
        out.append(picked)
    return out


@torch.no_grad()
def scale_all(q: QNetwork, k: float) -> QNetwork:
    """Push D: all three layers times k (biases times k, k^2, k^3). Same function, outputs times k^3."""
    return rescale(q, [k, k, k])


@torch.no_grad()
def scale_last(q: QNetwork, k: float) -> QNetwork:
    """The control for push D: exactly the same function as scale_all(q, k), made by changing only the last layer."""
    return rescale(q, [1.0, 1.0, k ** 3])


def factor_for_norm(q: QNetwork, target: float) -> float:
    """The k for which scale_all(q, k) has weight norm `target` (the norm grows with k)."""
    low, high = math.log(1e-3), math.log(1e3)
    for _ in range(60):
        middle = (low + high) / 2
        if weight_norm(scale_all(q, math.exp(middle))) < target:
            low = middle
        else:
            high = middle
    return math.exp((low + high) / 2)


@torch.no_grad()
def unit_scales(q: QNetwork, layer: int, c: torch.Tensor) -> QNetwork:
    """Push E: hidden unit u of `layer` gets incoming weights and bias times c[u] and outgoing weights divided by
    c[u]. The function is unchanged (ReLU keeps positive scalings); the unit sizes, and so the SRank, change."""
    q = copy.deepcopy(q)
    q.trunk[layer].weight *= c[:, None]
    q.trunk[layer].bias *= c
    following = q.trunk[1] if layer == 0 else q.head
    following.weight /= c[None, :]
    return q


def spread_for_srank(q: QNetwork, z: torch.Tensor, goal: float, largest: float, states, actions, eps: float) -> float:
    """The smallest spread sigma, up to `largest`, for which unit sizes exp(sigma * z) in the last hidden layer
    give an SRank of at most `goal` (the SRank falls as sigma grows)."""
    def srank(sigma: float) -> int:
        return effective_rank(unit_scales(q, 1, torch.exp(sigma * z)), states, actions, eps)
    if srank(0.0) <= goal:
        return 0.0
    if srank(largest) > goal:
        return largest
    low, high = 0.0, largest
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (low, middle) if srank(middle) <= goal else (middle, high)
    return high


# ---- building the whole set ----
# ---- building the whole set ----

def shares(q: QNetwork, data: Data, cfg: dict) -> dict:
    """Per-layer and average shares on the diagnostic inputs."""
    d = cfg["diagnostics"]
    rows = data.rows(d["n_inputs"], d["input_seed"])
    per_layer = per_layer_activation_diagnostics(q, data.obs[rows], data.actions[rows], d["dormant_tau"])["per_layer"]
    return {key: [layer[name] for layer in per_layer] for key, name in
            (("dead", "dead_fraction"), ("dormant", "dormant_ratio"), ("linearized", "linearized_fraction"))}


def average(values) -> float:
    return sum(values) / len(values)


def unevenness(q: QNetwork, reference: list[float]) -> float:
    growth = layer_growth(q, reference)
    return max(growth) / min(growth)


def carried(intended: float, achieved: float, cfg: dict) -> dict:
    """Did the targeted diagnostic move at least half as far as intended?"""
    done = intended > 0 and achieved >= cfg["push"]["carried_out_fraction"] * intended
    return {"intended": intended, "achieved": achieved, "carried_out": bool(done)}


def build(env: str, worst_paths: list[Path], out_dir: Path) -> list[dict]:
    """Add each property to new critics 0-2 and remove it from the worst learners. One record per critic."""
    cfg = load_config()
    p = cfg["push"]
    torch.set_num_threads(cfg["threads"])
    data = load_data(env, cfg)
    d = cfg["diagnostics"]
    diag = data.rows(d["n_inputs"], d["input_seed"])
    S, A = data.obs[diag], data.actions[diag]
    all_S, all_A = data.obs[data.usable], data.actions[data.usable]

    new = [new_critic(data, cfg, s) for s in range(cfg["lost_plasticity"]["n_new_critics"])]
    reference = reference_sizes(new)
    new_shares = [shares(q, data, cfg) for q in new]
    new_dormant = average([average(s["dormant"]) for s in new_shares])
    new_linearized = average([average(s["linearized"]) for s in new_shares])
    new_uneven = average([unevenness(q, reference) for q in new])
    new_norm = average([weight_norm(q) for q in new])

    worst = []
    for path in worst_paths:
        q, saved = load_critic(path, data, cfg)
        worst.append((q, saved["meta"]))
    if not worst:
        raise SystemExit("no critic has lost plasticity: nothing to match the pushes to")

    # matched strength: what the worst learners have on average, layer by layer
    worst_shares = [shares(q, data, cfg) for q, _ in worst]
    matched_dead = [average([s["dead"][i] for s in worst_shares]) for i in LAYERS]
    matched_lin = [average([s["linearized"][i] for s in worst_shares]) for i in LAYERS]
    worst_growth = [layer_growth(q, reference) for q, _ in worst]
    matched_c = proportions([average([g[i] for g in worst_growth]) for i in range(3)])
    floor_c = proportions(p["v11_pattern"])  # the weakest unevenness a push may use
    matched_norm = average([weight_norm(q) for q, _ in worst])
    matched_srank = average([effective_rank(q, S, A, d["srank_eps"]) for q, _ in worst])

    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("*.pt")):  # mixing two sets would mix their results too
        raise SystemExit(f"{out_dir} already holds pushed critics. Move it and their files in "
                         "results/tests/ aside before building a new set.")
    records = []

    def save(q, meta):
        name = f"{meta['env']}_{meta['condition']}_seed{meta['seed']}_{meta['updates']}__{meta['push']}"
        torch.save({"q": q.state_dict(), "meta": meta}, out_dir / f"{name}.pt")
        records.append(meta)

    def targets(own: list[float], matched: list[float], least: float) -> list[float]:
        """What the worst learners have, but never less than `least` (and at most max_share)."""
        return [min(max(m, least, o), p["max_share"]) for o, m in zip(own, matched)]

    # ---- add each property to new critics ----
    for seed in p["add_seeds"]:
        base = new_critic(data, cfg, seed)
        own = shares(base, data, cfg)
        meta = {"env": env, "condition": "new", "seed": seed, "updates": 0}

        goal = targets(own["dead"], matched_dead, p["min_share_dead"])
        q = switch_off(base, S, A, goal, torch.Generator().manual_seed(3000 + seed), p["dead_bias"])
        save(q, {**meta, "push": "add_A", **carried(
            average(goal) - average(own["dead"]), average(shares(q, data, cfg)["dead"]) - average(own["dead"]), cfg)})

        goal = targets(own["linearized"], matched_lin, p["min_share_linearized"])
        q = make_linear(base, S, A, all_S, all_A, goal, torch.Generator().manual_seed(4000 + seed), p["linear_margin"])
        save(q, {**meta, "push": "add_B", **carried(
            average(goal) - average(own["linearized"]),
            average(shares(q, data, cfg)["linearized"]) - average(own["linearized"]), cfg)})

        before = unevenness(base, reference)
        c = matched_c if max(matched_c) / min(matched_c) >= max(floor_c) / min(floor_c) else floor_c
        q = rescale(base, c)
        save(q, {**meta, "push": "add_C", **carried(max(c) / min(c) - before, unevenness(q, reference) - before, cfg)})

        own_norm = weight_norm(base)
        goal_norm = max(matched_norm, own_norm * (1 + p["norm_extra"]))
        k = factor_for_norm(base, goal_norm)
        q = scale_all(base, k)
        save(q, {**meta, "push": "add_D", **carried(goal_norm - own_norm, weight_norm(q) - own_norm, cfg)})
        save(scale_last(base, k), {**meta, "push": "addcontrol_D"})

        own_rank = effective_rank(base, S, A, d["srank_eps"])
        goal_rank = max(min(matched_srank, own_rank * (1 - p["min_drop_fraction"])), own_rank * (1 - p["max_share"]))
        z = torch.randn(len(base.head.weight[0]), generator=torch.Generator().manual_seed(7000 + seed))
        sigma = spread_for_srank(base, z, goal_rank, p["spread_max"], S, A, d["srank_eps"])
        q = unit_scales(base, 1, torch.exp(sigma * z))
        save(q, {**meta, "push": "add_E", **carried(
            own_rank - goal_rank, own_rank - effective_rank(q, S, A, d["srank_eps"]), cfg)})
        save(unit_scales(base, 0, torch.exp(sigma * z)), {**meta, "push": "addcontrol_E"})

    # ---- remove each property from the worst learners ----
    for n, (q, source) in enumerate(worst):
        meta = {k: source[k] for k in ("env", "condition", "seed", "updates")}
        masks = unit_masks(q, S, A, d["dormant_tau"])
        now = shares(q, data, cfg)
        for letter, kind, usual in (("A", "dormant", new_dormant), ("B", "linearized", new_linearized)):
            marked = [layer[kind] for layer in masks]
            fresh_seed = 5000 + n
            removed = recycle(q, marked, data, cfg, fresh_seed)
            before = average(now[kind])
            save(removed, {**meta, "push": f"remove_{letter}", **carried(
                before - usual, before - average(shares(removed, data, cfg)[kind]), cfg)})
            gen = torch.Generator().manual_seed(6000 + 10 * n + (letter == "B"))
            control = recycle(q, random_masks(marked, gen), data, cfg, fresh_seed)
            save(control, {**meta, "push": f"control_{letter}"})

        own_c = proportions(layer_growth(q, reference))
        removed = rescale(q, [1.0 / c for c in own_c])
        before = unevenness(q, reference)
        save(removed, {**meta, "push": "remove_C", **carried(
            before - new_uneven, before - unevenness(removed, reference), cfg)})

        before = weight_norm(q)
        k = factor_for_norm(q, new_norm)
        removed = scale_all(q, k)
        save(removed, {**meta, "push": "remove_D", **carried(before - new_norm, before - weight_norm(removed), cfg)})
        save(scale_last(q, k), {**meta, "push": "control_D"})
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--worst", nargs="+", help="checkpoints of the worst learners (default: from the test results)")
    a = p.parse_args()
    cfg = load_config()

    if a.worst:
        paths = [Path(s) for s in a.worst]
    else:
        chosen = worst_learners(load_rows(HERE / "results" / "tests"), a.env, cfg)
        paths = [checkpoint_path(CHECKPOINTS, a.env, r["condition"], r["seed"], r["updates"]) for r in chosen]
    print("worst learners:", *[path.name for path in paths], sep="\n  ")

    for record in build(a.env, paths, PUSHED / a.env):
        check = "" if "carried_out" not in record else (
            f"intended {record['intended']:.3f}  achieved {record['achieved']:.3f}  "
            f"{'ok' if record['carried_out'] else 'NOT CARRIED OUT'}")
        print(f"{record['condition']:15s} seed{record['seed']} {record['push']:16s} {check}")


if __name__ == "__main__":
    main()
