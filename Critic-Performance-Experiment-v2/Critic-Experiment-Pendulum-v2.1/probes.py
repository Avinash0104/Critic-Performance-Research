"""v1.1's two probes, run on saved v2 critics. Settings are v1.1's.

    python probes.py --run results/v2

Probe 1: reset the last layer, then fit a fixed random network's outputs (200 steps).
Probe 2: keep the critic as it is and do TD learning for a fixed random policy (200 steps).
ratio = new critic's final error / tested critic's final error (below 1 = worse than new).

Writes <run>/results/probes.csv. Existing results are not changed.
"""
from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from data import load_config, load_data
from networks import Actor, QNetwork, soft_update
from train import load_critic, new_critic

ENV = "pendulum"
STEPS, LR, BATCH, N_STATES = 200, 0.0003, 256, 1024  # v1.1's diagnostics block
SEED = 500_000       # one fixed probe set for every critic
FRESH_SEED = 12_345  # the new network each critic is compared with
ACTION_SCALE, ACTION_BIAS = 2.0, 0.0  # Pendulum torque is in [-2, 2]


def probe_random_target(q: QNetwork, states, actions, target_y) -> float:
    net = copy.deepcopy(q)
    torch.manual_seed(SEED)  # the same new last layer for every critic
    net.head = torch.nn.Linear(net.head.in_features, net.head.out_features)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    for _ in range(STEPS):
        loss = F.mse_loss(net(states, actions), target_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return F.mse_loss(net(states, actions), target_y).item()


def probe_td_other_policy(q: QNetwork, policy: Actor, minibatches: list, gamma: float, tau: float) -> float:
    net, target = copy.deepcopy(q), copy.deepcopy(q)
    torch.manual_seed(SEED + 1)  # the same sampled actions for every critic
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    last = None
    for s, a, r, s2, d in minibatches:
        with torch.no_grad():
            a2, _ = policy.sample(s2)
            y = r + gamma * (1 - d) * target(s2, a2)
        loss = F.mse_loss(net(s, a), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        soft_update(target, net, tau)
        last = loss.item()
    return last


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="results/v2", help="folder that holds checkpoints/ and results/")
    run = Path(p.parse_args().run)

    cfg = load_config()
    torch.set_num_threads(cfg["threads"])
    data = load_data(ENV, cfg)
    gamma, tau = cfg["train"]["gamma"], cfg["train"]["tau"]

    draw = torch.Generator().manual_seed(SEED + 2_000_000)
    idx = torch.randint(0, len(data.obs), (N_STATES,), generator=draw)
    states, actions = data.obs[idx], data.actions[idx]
    minibatches = []
    for _ in range(STEPS):
        i = torch.randint(0, len(data.obs), (BATCH,), generator=draw)
        minibatches.append((data.obs[i], data.actions[i], data.rewards[i], data.next_obs[i], data.dones[i]))

    torch.manual_seed(SEED)
    policy = Actor(data.obs_dim, data.act_dim, ACTION_SCALE, ACTION_BIAS, cfg["network"]["hidden_dim"])
    for weight in policy.parameters():
        weight.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED + 3)
        target_net = QNetwork(data.obs_dim, data.act_dim, cfg["network"]["hidden_dim"])
    with torch.no_grad():
        target_y = target_net(states, actions)

    def both(q: QNetwork) -> tuple[float, float]:
        return (probe_random_target(q, states, actions, target_y),
                probe_td_other_policy(q, policy, minibatches, gamma, tau))

    fresh = both(new_critic(data, cfg, FRESH_SEED))

    critics = [({"condition": "new", "seed": s, "updates": 0, "push": ""}, new_critic(data, cfg, s))
               for s in range(cfg["lost_plasticity"]["n_new_critics"])]
    saved = sorted((run / "checkpoints").glob(f"{ENV}_plain_seed*.pt"))
    saved += sorted((run / "checkpoints" / "pushed" / ENV).glob("*.pt"))
    if not saved:
        raise SystemExit(f"no checkpoints under {run / 'checkpoints'}")
    for path in saved:
        q, stored = load_critic(path, data, cfg)
        meta = stored.get("meta", stored)
        critics.append(({k: meta[k] for k in ("condition", "seed", "updates", "push")}, q))

    rows = []
    for meta, q in critics:
        error1, error2 = both(q)
        rows.append({**meta, "probe1_error": error1, "probe1_ratio": fresh[0] / error1,
                     "probe2_error": error2, "probe2_ratio": fresh[1] / error2})
        print(f"{meta['condition']:5s} seed{meta['seed']} {meta['updates']:>6} {meta['push']:13s} "
              f"probe1 {error1:.4g} (ratio {fresh[0] / error1:.3f})   "
              f"probe2 {error2:.4g} (ratio {fresh[1] / error2:.3f})", flush=True)

    out = run / "results" / "probes.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
