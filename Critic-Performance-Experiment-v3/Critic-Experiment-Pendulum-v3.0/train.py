"""Training uses one setup and one seed."""
from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import HERE, Data, load_config, load_data, new_critic, save_torch
from measures import layer_norms
from networks import QNetwork, soft_update

CHECKPOINTS = HERE / "checkpoints"
LOGS = HERE / "results" / "train_logs"
LOG_HEADER = ["update", "td_loss", "td_loss_over_rho2", "mean_q", "mean_abs_q",
              "norm_l1", "norm_l2", "norm_l3"]


def checkpoint_path(folder: Path, setup: str, seed: int, updates: int):
    return Path(folder) / f"{setup}_seed{seed}_{updates}.pt"


def hidden_norms(q: QNetwork):
    """Size of the joint vector [W, b] of each of the two hidden layers."""
    return [torch.cat([l.weight.detach().flatten(), l.bias.detach()]).norm().item() for l in q.trunk]


@torch.no_grad()
def project(q: QNetwork, start: list[float]):
    for layer, norm in zip(q.trunk, start):
        now = torch.cat([layer.weight.flatten(), layer.bias]).norm()
        layer.weight.mul_(norm / now)
        layer.bias.mul_(norm / now)


class Trainer:
    """Trains a critic by offline TD on the data's next actions, optionally holding scale."""

    def __init__(self, data: Data, cfg: dict, seed: int, rho: float, do_project: bool):
        t = cfg["train"]
        self.data, self.t, self.do_project = data, t, do_project
        self.goal_rewards = rho * data.rewards  # rho scales the rewards, which scales the whole value function
        self.q = new_critic(data, cfg, seed)
        self.target = copy.deepcopy(self.q)
        self.start_norms = hidden_norms(self.q)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=t["lr"])
        self.batch_rng = torch.Generator().manual_seed(t["batch_seed_offset"] + seed)
        self.step = 0

    def update(self):
        d, t = self.data, self.t
        rows = d.usable[torch.randint(0, len(d.usable), (t["batch_size"],), generator=self.batch_rng)]
        obs, actions = d.obs[rows], d.actions[rows]
        with torch.no_grad():
            bootstrap = self.target(d.next_obs[rows], d.next_actions[rows])
            goal = self.goal_rewards[rows] + t["gamma"] * (1.0 - d.dones[rows]) * bootstrap
        td = F.mse_loss(self.q(obs, actions), goal)
        self.optimizer.zero_grad()
        td.backward()
        self.optimizer.step()
        # for scale_held, put each hidden layer back to its starting size after every update
        if self.do_project:
            project(self.q, self.start_norms)
        soft_update(self.target, self.q, t["tau"])
        self.step += 1
        return td.item()

    def state(self):
        return {"q": self.q.state_dict(), "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
                "batch_rng": self.batch_rng.get_state(), "step": self.step}

    def load(self, s: dict):
        self.q.load_state_dict(s["q"])
        self.target.load_state_dict(s["target"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.batch_rng.set_state(s["batch_rng"])
        self.step = s["step"]


def train(setup: str, seed: int, updates: int | None = None, ckpt_dir: Path = CHECKPOINTS,
          log_dir: Path = LOGS, cfg: dict | None = None):
    """Trains a critic and saves its checkpoints, continuing from the last one."""
    cfg = cfg or load_config()
    t = cfg["train"]
    torch.set_num_threads(cfg["threads"])
    data = load_data(cfg)
    updates = updates or t["updates"]
    ckpt_dir, log_dir = Path(ckpt_dir), Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    name = f"{setup}_seed{seed}"
    if checkpoint_path(ckpt_dir, setup, seed, updates).exists():
        print(f"{name}: already trained to {updates}")
        return True
    if (ckpt_dir / f"{name}.diverged").exists():
        print(f"{name}: diverged earlier, left out")
        return False

    rho, do_project = cfg["setups"][setup]["rho"], cfg["setups"][setup]["project"]
    trainer = Trainer(data, cfg, seed, rho, do_project)
    saves = sorted({u for u in t["checkpoints"] if u <= updates} | {updates})
    done = [u for u in saves if checkpoint_path(ckpt_dir, setup, seed, u).exists()]
    if done:
        trainer.load(torch.load(checkpoint_path(ckpt_dir, setup, seed, max(done)), weights_only=True))

    log_file = log_dir / f"{name}.csv"
    kept = []
    if done and log_file.exists():
        with open(log_file, newline="") as handle:
            # when resuming, keep the log rows up to the loaded checkpoint
            kept = [r for r in list(csv.reader(handle))[1:] if int(r[0]) <= trainer.step]

    # the largest Q a critic could correctly reach, so anything beyond it has diverged
    limit = rho * data.rewards[data.usable].abs().max().item() / (1.0 - t["gamma"])
    began = time.time()
    with open(log_file, "w", newline="") as handle:
        log = csv.writer(handle)
        log.writerow(LOG_HEADER)
        log.writerows(kept)
        td_sum = count = 0.0
        while trainer.step < updates:
            td_sum, count = td_sum + trainer.update(), count + 1
            step = trainer.step
            if step % t["log_every"] == 0 or step in saves:
                with torch.no_grad():
                    values = trainer.q(data.obs[data.usable], data.actions[data.usable])
                mean_abs = values.abs().mean().item()
                # td_loss is the average over the updates since the last row
                # the second value is the td loss on a common scale, so setups with different rho compare
                log.writerow([step, td_sum / count, td_sum / count / rho ** 2,
                              values.mean().item(), mean_abs, *layer_norms(trainer.q)])
                handle.flush()
                td_sum = count = 0.0
                if not math.isfinite(mean_abs) or mean_abs > limit:
                    message = f"{name}: diverged at update {step} (mean |Q| {mean_abs:.3g}, limit {limit:.3g})"
                    (ckpt_dir / f"{name}.diverged").write_text(message + "\n")
                    print(message, flush=True)
                    return False
            if step in saves:
                save_torch(trainer.state(), checkpoint_path(ckpt_dir, setup, seed, step))
                print(f"{name}: {step}/{updates}  ({time.time() - began:.0f}s)", flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", required=True, choices=list(load_config()["setups"]))
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    train(a.setup, a.seed)
