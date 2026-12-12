"""The learning test (PLAN.md section 6) with the diagnostics (section 7) measured first.

    python test.py --env lunarlander --new 0 1 2 3 4 5 6 7 8 9
    python test.py --env lunarlander --critics "checkpoints/lunarlander_*.pt"

Each tested critic gets one file in results/tests/; analyze.py collects them into
results/tests.csv. A critic that already has a file is skipped (use --force).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import ENVS, HERE, Data, load_config, load_data
from diagnostics import all_diagnostics, reference_sizes
from networks import QNetwork
from train import load_critic, new_critic, random_network

TESTS = HERE / "results" / "tests"


def make_offset(data: Data, cfg: dict, states: torch.Tensor, actions: torch.Tensor, seed: int) -> torch.Tensor:
    """The random offset: sin(1e5 * offset_net(s, a)), where offset_net is a fixed random network."""
    offset_net = random_network(data, cfg, seed)
    with torch.no_grad():
        return torch.sin(cfg["test"]["offset_scale"] * offset_net(states, actions))


def learn_offset(q: QNetwork, states: torch.Tensor, actions: torch.Tensor, offset: torch.Tensor,
                 lr: float, cfg: dict) -> tuple[float, float]:
    """Train a copy to output (its own output + offset). Returns the (late, early) remaining error."""
    t = cfg["test"]
    with torch.no_grad():
        goal = q(states, actions) + offset
    net = copy.deepcopy(q)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scale = offset.var().item()
    windows = {"late": t["late_window"], "early": t["early_window"]}
    errors = {name: [] for name in windows}
    draw = torch.Generator().manual_seed(t["batch_seed"])  # the same batches for every critic
    for step in range(1, t["steps"] + 1):
        if len(states) > t["batch_size"]:  # more points than one batch: draw a batch
            pick = torch.randint(0, len(states), (t["batch_size"],), generator=draw)
            loss = F.mse_loss(net(states[pick], actions[pick]), goal[pick])
        else:
            loss = F.mse_loss(net(states, actions), goal)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % t["record_every"] == 0:
            inside = [name for name, (first, last) in windows.items() if first <= step <= last]
            if inside:
                with torch.no_grad():
                    error = F.mse_loss(net(states, actions), goal).item() / scale
                for name in inside:
                    errors[name].append(error)
    return statistics.median(errors["late"]), statistics.median(errors["early"])


def test_points(env: str, cfg: dict) -> int:
    """How many points the random offset is learned on (an environment may set its own number)."""
    return cfg["envs"][env].get("test_inputs", cfg["test"]["n_inputs"])


def learning_test(q: QNetwork, data: Data, cfg: dict, n_points: int) -> dict:
    """Best learning rate on random offset A, then B at that rate; the score is their average."""
    t = cfg["test"]
    rows = data.rows(n_points, t["input_seed"])
    states, actions = data.obs[rows], data.actions[rows]
    offset_a = make_offset(data, cfg, states, actions, t["offset_seed_a"])
    offset_b = make_offset(data, cfg, states, actions, t["offset_seed_b"])

    on_a = {lr: learn_offset(q, states, actions, offset_a, lr, cfg) for lr in t["learning_rates"]}
    best = min(on_a, key=lambda lr: on_a[lr][0] if math.isfinite(on_a[lr][0]) else math.inf)
    late_b, early_b = learn_offset(q, states, actions, offset_b, best, cfg)

    result = {
        "score": (on_a[best][0] + late_b) / 2,
        "early_score": (on_a[best][1] + early_b) / 2,
        "best_lr": best,
    }
    for lr, (late, _) in on_a.items():
        result[f"offset_a_lr_{lr:g}"] = late
    result["offset_b"] = late_b
    return result


def reference_for(data: Data, cfg: dict) -> list[float]:
    return reference_sizes([new_critic(data, cfg, s) for s in range(cfg["lost_plasticity"]["n_new_critics"])])


def diagnose(q: QNetwork, data: Data, cfg: dict, reference: list[float]) -> dict:
    d = cfg["diagnostics"]
    rows = data.rows(d["n_inputs"], d["input_seed"])
    return all_diagnostics(q, data.obs[rows], data.actions[rows], reference, d["dormant_tau"], d["srank_eps"])


def test_id(meta: dict) -> str:
    name = f"{meta['env']}_{meta['condition']}_seed{meta['seed']}_{meta['updates']}"
    return f"{name}__{meta['push']}" if meta["push"] else name


def test_critic(q: QNetwork, meta: dict, data: Data, cfg: dict, reference: list[float]) -> dict:
    diagnostics = diagnose(q, data, cfg, reference)  # before the test
    row = {
        "environment": meta["env"], "condition": meta["condition"], "seed": meta["seed"],
        "updates": meta["updates"], "push": meta["push"],
        **learning_test(q, data, cfg, test_points(meta["env"], cfg)), **diagnostics,
    }
    for key in ("intended", "achieved", "carried_out"):  # set for pushed critics
        row[key] = meta.get(key, "")
    return row


def expand(patterns: list[str]) -> list[Path]:
    """Windows shells do not expand wildcards, so do it here."""
    paths = []
    for pattern in patterns:
        found = sorted(glob.glob(pattern))
        if not found:
            raise SystemExit(f"no file matches {pattern}")
        paths += [Path(f) for f in found]
    return paths


def load_v11(path: Path, env: str, data: Data, cfg: dict) -> tuple[QNetwork, dict]:
    """Q1 of a v1.1 checkpoint (used by the stage 0 check)."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    q = QNetwork(data.obs_dim, data.act_dim, cfg["network"]["hidden_dim"])
    q.load_state_dict({k[3:]: v for k, v in saved["critic"].items() if k.startswith("q1.")})
    algo, seed, step = re.match(r"(.+)_seed(\d+)_offline_step(\d+)", path.stem).groups()
    return q, {"env": env, "condition": f"v11_{algo}", "seed": int(seed), "updates": int(step), "push": ""}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--new", type=int, nargs="+", default=[], help="new critic numbers")
    p.add_argument("--critics", nargs="+", default=[], help="critics saved by train.py or push.py")
    p.add_argument("--v11", nargs="+", default=[], help="v1.1 checkpoints (Q1 is tested)")
    p.add_argument("--out", default=str(TESTS))
    p.add_argument("--force", action="store_true", help="test again even if a result exists")
    a = p.parse_args()

    cfg = load_config()
    torch.set_num_threads(cfg["threads"])
    data = load_data(a.env, cfg)
    reference = reference_for(data, cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for seed in a.new:
        meta = {"env": a.env, "condition": "new", "seed": seed, "updates": 0, "push": ""}
        jobs.append((new_critic(data, cfg, seed), meta))
    for path in expand(a.critics):
        q, saved = load_critic(path, data, cfg)
        if saved["meta"]["env"] != a.env:
            raise SystemExit(f"{path} belongs to {saved['meta']['env']}, not {a.env}")
        jobs.append((q, saved["meta"]))
    for path in expand(a.v11):
        jobs.append(load_v11(path, a.env, data, cfg))

    for q, meta in jobs:
        file = out / f"{test_id(meta)}.json"
        if file.exists() and not a.force:
            print(f"{test_id(meta)}: already tested")
            continue
        began = time.time()
        row = test_critic(q, meta, data, cfg, reference)
        partial = file.with_suffix(".part")
        partial.write_text(json.dumps(row, indent=1))
        os.replace(partial, file)
        print(f"{test_id(meta)}: score {row['score']:.3f}  early {row['early_score']:.3f}  "
              f"best lr {row['best_lr']:g}  ({time.time() - began:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
