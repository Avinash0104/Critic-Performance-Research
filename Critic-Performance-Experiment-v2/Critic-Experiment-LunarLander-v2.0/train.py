"""Train one critic: one environment, one seed."""
from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import ENVS, HERE, Data, load_config, load_data
from networks import QNetwork, soft_update

CONDITIONS = ("plain",)
CHECKPOINTS = HERE / "checkpoints"
LOGS = HERE / "results" / "train_logs"


def new_critic(data: Data, cfg: dict, seed: int):
    """New critic number `seed`: freshly initialised, never trained."""
    torch.manual_seed(seed)
    return QNetwork(data.obs_dim, data.act_dim, cfg["network"]["hidden_dim"])


def random_network(data: Data, cfg: dict, seed: int):
    """A fixed random network (made-up rewards, offset networks). Leaves the global random state alone."""
    with torch.random.fork_rng(devices=[]):
        return new_critic(data, cfg, seed)


def checkpoint_path(folder, env: str, condition: str, seed: int, updates: int):
    return Path(folder) / f"{env}_{condition}_seed{seed}_{updates}.pt"


def load_critic(path, data: Data, cfg: dict):
    """A saved critic, and everything stored with it."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    q = QNetwork(data.obs_dim, data.act_dim, cfg["network"]["hidden_dim"])
    q.load_state_dict(saved["q"])
    return q, saved


def train(env: str, condition: str, seed: int, updates: int | None = None, resume: bool = False,
          ckpt_dir: Path = CHECKPOINTS, log_dir: Path = LOGS):
    """Trains a critic and saves its checkpoints, stopping if it diverges."""
    cfg = load_config()
    t = cfg["train"]
    torch.set_num_threads(cfg["threads"])
    data = load_data(env, cfg)
    updates = updates or t["updates"]
    ckpt_dir, log_dir = Path(ckpt_dir), Path(log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    name = f"{env}_{condition}_seed{seed}"

    if checkpoint_path(ckpt_dir, env, condition, seed, updates).exists():
        print(f"{name}: already trained to {updates}")
        return True

    q = new_critic(data, cfg, seed)
    target = copy.deepcopy(q)
    optimizer = torch.optim.Adam(q.parameters(), lr=t["lr"])
    batch_rng = torch.Generator().manual_seed(1000 + seed)
    start = 0

    if resume:
        done = [int(p.stem.rsplit("_", 1)[1]) for p in ckpt_dir.glob(f"{name}_*.pt")]
        done = [u for u in done if u < updates]
        if not done:
            raise SystemExit(f"{name}: no checkpoint to resume from in {ckpt_dir}")
        saved = torch.load(checkpoint_path(ckpt_dir, env, condition, seed, max(done)), weights_only=True)
        q.load_state_dict(saved["q"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        batch_rng.set_state(saved["batch_rng"])
        start = saved["meta"]["updates"]

    rewards = data.rewards

    saves = sorted({u for u in t["checkpoints"] if u <= updates} | {updates})
    log_file = log_dir / f"{name}.csv"
    new_log = not (resume and log_file.exists())
    began = time.time()

    with open(log_file, "w" if new_log else "a", newline="") as handle:
        log = csv.writer(handle)
        if new_log:
            log.writerow(["update", "loss", "mean_q", "mean_abs_q", "limit"])

        for step in range(start + 1, updates + 1):
            rows = data.usable[torch.randint(0, len(data.usable), (t["batch_size"],), generator=batch_rng)]

            with torch.no_grad():
                # the next action is the one the dataset took next, not a policy action
                bootstrap = target(data.next_obs[rows], data.next_actions[rows])
                goal = rewards[rows] + t["gamma"] * (1.0 - data.dones[rows]) * bootstrap
            loss = F.mse_loss(q(data.obs[rows], data.actions[rows]), goal)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            soft_update(target, q, t["tau"])

            if step % t["log_every"] == 0 or step in saves:
                with torch.no_grad():
                    values = q(data.obs[data.usable], data.actions[data.usable])
                mean_abs = values.abs().mean().item()
                # the largest Q a critic could correctly reach, so anything beyond it has diverged
                limit = rewards[data.usable].abs().max().item() / (1.0 - t["gamma"])
                log.writerow([step, loss.item(), values.mean().item(), mean_abs, limit])
                handle.flush()
                if not math.isfinite(mean_abs) or mean_abs > limit:
                    message = f"{name}: diverged at update {step} (mean |Q| {mean_abs:.3g}, limit {limit:.3g})"
                    (ckpt_dir / f"{name}.diverged").write_text(message + "\n")
                    print(message)
                    return False
                if step % 10_000 == 0:
                    print(f"{name}: {step}/{updates}  mean Q {values.mean().item():.1f}  "
                          f"{time.time() - began:.0f}s", flush=True)

            if step in saves:
                torch.save({
                    "q": q.state_dict(), "target": target.state_dict(),
                    "optimizer": optimizer.state_dict(), "batch_rng": batch_rng.get_state(),
                    "meta": {"env": env, "condition": condition, "seed": seed, "updates": step,
                             "push": ""},  # filled in for pushed critics
                }, checkpoint_path(ckpt_dir, env, condition, seed, step))
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--condition", default="plain", choices=CONDITIONS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--updates", type=int, help="default: train.updates in config.yaml")
    p.add_argument("--resume", action="store_true", help="continue from the latest saved checkpoint")
    p.add_argument("--out", help="trial run: write checkpoints and log into this folder instead")
    a = p.parse_args()
    folders = {"ckpt_dir": a.out, "log_dir": a.out} if a.out else {}
    ok = train(a.env, a.condition, a.seed, a.updates, a.resume, **folders)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
