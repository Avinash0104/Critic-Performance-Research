"""Training (PLAN.md sections 4 and 5): one arm, one seed; and the T3 reference critic.

    python train.py --arm A1 --seed 0
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import HERE, Data, load_config, load_data, new_critic, save_torch, test_points
from measures import layer_norms, srank_of_layer2
from networks import QNetwork, make_heads, soft_update

CHECKPOINTS = HERE / "checkpoints"
LOGS = HERE / "results" / "train_logs"
LOG_HEADER = ["update", "td_loss", "td_loss_over_rho2", "infer_loss", "mean_q", "mean_abs_q",
              "norm_l1", "norm_l2", "norm_l3", "srank2"]


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_seed{seed}"


def checkpoint_path(folder: Path, arm: str, seed: int, updates: int) -> Path:
    return Path(folder) / f"{run_name(arm, seed)}_{updates}.pt"


def hidden_norms(q: QNetwork) -> list[float]:
    """Size of the joint vector [W, b] of each of the two hidden layers."""
    return [torch.cat([l.weight.detach().flatten(), l.bias.detach()]).norm().item() for l in q.trunk]


@torch.no_grad()
def project(q: QNetwork, start: list[float]) -> None:
    for layer, norm in zip(q.trunk, start):
        now = torch.cat([layer.weight.flatten(), layer.bias]).norm()
        layer.weight.mul_(norm / now)
        layer.bias.mul_(norm / now)


class Trainer:
    """Offline TD on the data's own next actions, with the arm's two optional changes."""

    def __init__(self, data: Data, cfg: dict, seed: int, rho: float, do_project: bool, infer: dict | None,
                 rewards: torch.Tensor):
        t = cfg["train"]
        self.data, self.t, self.rho, self.do_project, self.infer = data, t, rho, do_project, infer
        self.goal_rewards = rho * rewards
        self.q = new_critic(data, cfg, seed)
        self.target = copy.deepcopy(self.q)
        self.start_norms = hidden_norms(self.q)
        params = list(self.q.parameters())
        if infer:
            self.heads = make_heads(cfg["network"]["hidden_dim"], infer["heads"], infer["head_seed_offset"] + seed)
            self.q0 = copy.deepcopy(self.q).requires_grad_(False)
            self.heads0 = copy.deepcopy(self.heads).requires_grad_(False)
            params += list(self.heads.parameters())
        self.optimizer = torch.optim.Adam(params, lr=t["lr"])
        self.batch_rng = torch.Generator().manual_seed(t["batch_seed_offset"] + seed)
        self.step = 0

    def update(self) -> tuple[float, float]:
        d, t = self.data, self.t
        rows = d.usable[torch.randint(0, len(d.usable), (t["batch_size"],), generator=self.batch_rng)]
        obs, actions = d.obs[rows], d.actions[rows]
        with torch.no_grad():
            bootstrap = self.target(d.next_obs[rows], d.next_actions[rows])
            goal = self.goal_rewards[rows] + t["gamma"] * (1.0 - d.dones[rows]) * bootstrap
        features = self.q.features(obs, actions)
        td = F.mse_loss(self.q.head(features), goal)
        loss, extra = td, 0.0
        if self.infer:
            with torch.no_grad():
                wanted = self.infer["beta"] * self.heads0(self.q0.features(obs, actions))
            penalty = self.infer["alpha"] * (self.heads(features) - wanted).pow(2).mean(dim=0).sum()
            loss = td + penalty
            extra = penalty.item()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.do_project:
            project(self.q, self.start_norms)
        soft_update(self.target, self.q, t["tau"])
        self.step += 1
        return td.item(), extra

    def state(self) -> dict:
        s = {"q": self.q.state_dict(), "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
             "batch_rng": self.batch_rng.get_state(), "step": self.step}
        if self.infer:
            s["heads"] = self.heads.state_dict()
        return s

    def load(self, s: dict) -> None:
        self.q.load_state_dict(s["q"])
        self.target.load_state_dict(s["target"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.batch_rng.set_state(s["batch_rng"])
        self.step = s["step"]
        if self.infer:
            self.heads.load_state_dict(s["heads"])


def arm_setup(cfg: dict, arm: str) -> tuple[float, bool, dict | None]:
    a = cfg["arms"][arm]
    infer = {**cfg["infer"], "beta": a["beta"], "alpha": a["alpha"]} if a["infer"] else None
    return a["rho"], a["project"], infer


def train(arm: str, seed: int, updates: int | None = None, ckpt_dir: Path = CHECKPOINTS,
          log_dir: Path = LOGS, cfg: dict | None = None) -> bool:
    """Train and save checkpoints, continuing from the last one. Returns False if the run diverged."""
    cfg = cfg or load_config()
    t = cfg["train"]
    torch.set_num_threads(cfg["threads"])
    data = load_data(cfg)
    updates = updates or t["updates"]
    ckpt_dir, log_dir = Path(ckpt_dir), Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(arm, seed)
    if checkpoint_path(ckpt_dir, arm, seed, updates).exists():
        print(f"{name}: already trained to {updates}")
        return True
    if (ckpt_dir / f"{name}.diverged").exists():
        print(f"{name}: diverged earlier, left out")
        return False

    rho, do_project, infer = arm_setup(cfg, arm)
    trainer = Trainer(data, cfg, seed, rho, do_project, infer, data.rewards)
    saves = sorted({u for u in t["checkpoints"] if u <= updates} | {updates})
    done = [u for u in saves if checkpoint_path(ckpt_dir, arm, seed, u).exists()]
    if done:
        trainer.load(torch.load(checkpoint_path(ckpt_dir, arm, seed, max(done)), weights_only=True))

    log_file = log_dir / f"{name}.csv"
    kept = []
    if done and log_file.exists():
        with open(log_file, newline="") as handle:
            kept = [r for r in list(csv.reader(handle))[1:] if int(r[0]) <= trainer.step]

    _, obs, actions = test_points(data, cfg)
    limit = rho * data.rewards[data.usable].abs().max().item() / (1.0 - t["gamma"])
    began = time.time()
    with open(log_file, "w", newline="") as handle:
        log = csv.writer(handle)
        log.writerow(LOG_HEADER)
        log.writerows(kept)
        td_sum = extra_sum = count = 0.0
        while trainer.step < updates:
            td, extra = trainer.update()
            td_sum, extra_sum, count = td_sum + td, extra_sum + extra, count + 1
            step = trainer.step
            if step % t["log_every"] == 0 or step in saves:
                with torch.no_grad():
                    values = trainer.q(data.obs[data.usable], data.actions[data.usable])
                mean_abs = values.abs().mean().item()
                # td_loss is the average over the updates since the last row
                log.writerow([step, td_sum / count, td_sum / count / rho ** 2, extra_sum / count,
                              values.mean().item(), mean_abs, *layer_norms(trainer.q),
                              srank_of_layer2(trainer.q, obs, actions, cfg["measure"]["srank_eps"])])
                handle.flush()
                td_sum = extra_sum = count = 0.0
                if not math.isfinite(mean_abs) or mean_abs > limit:
                    message = f"{name}: diverged at update {step} (mean |Q| {mean_abs:.3g}, limit {limit:.3g})"
                    (ckpt_dir / f"{name}.diverged").write_text(message + "\n")
                    print(message, flush=True)
                    return False
            if step in saves:
                save_torch(trainer.state(), checkpoint_path(ckpt_dir, arm, seed, step))
                print(f"{name}: {step}/{updates}  ({time.time() - began:.0f}s)", flush=True)
    return True


def made_up_reward(data: Data, cfg: dict) -> torch.Tensor:
    """b(s, a) of task T3: a fixed random network, mean 0 and the spread of the real reward."""
    net = new_critic(data, cfg, cfg["test"]["t3_seed"])
    with torch.no_grad():
        out = net(data.obs, data.actions)
    u = out[data.usable]
    return (out - u.mean()) / u.std() * data.rewards[data.usable].std()


def train_reference(seed: int, path: Path, updates: int | None = None, cfg: dict | None = None) -> None:
    """The T3 reference: plain TD (as arm A1) on reward r + b. Saved with its outputs on the test points."""
    cfg = cfg or load_config()
    torch.set_num_threads(cfg["threads"])
    path = Path(path)
    if path.exists():
        print(f"reference seed {seed}: already made")
        return
    data = load_data(cfg)
    updates = updates or cfg["test"]["t3_reference_updates"]
    trainer = Trainer(data, cfg, seed, 1.0, False, None, data.rewards + made_up_reward(data, cfg))
    began = time.time()
    while trainer.step < updates:
        trainer.update()
    _, obs, actions = test_points(data, cfg)
    with torch.no_grad():
        outputs = trainer.q(obs, actions)
    save_torch({"q": trainer.q.state_dict(), "outputs": outputs, "updates": updates, "seed": seed}, path)
    print(f"reference seed {seed}: {updates} updates, mean Q {outputs.mean().item():.1f}, "
          f"spread {outputs.std().item():.1f} ({time.time() - began:.0f}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--updates", type=int)
    a = p.parse_args()
    train(a.arm, a.seed, a.updates)
