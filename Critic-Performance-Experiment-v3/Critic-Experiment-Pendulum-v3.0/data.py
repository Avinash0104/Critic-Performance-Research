"""The config file, the offline dataset, new critics and saved critics.

    python data.py        # describe the dataset
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from networks import QNetwork

HERE = Path(__file__).resolve().parent


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))


class Data:
    """The offline dataset as tensors.

    `usable` lists the rows that are trained and tested on: the episode truly
    ended there, or the next row continues the same episode, so the next action
    is known.
    """

    def __init__(self, path: Path):
        d = np.load(path)
        obs, actions, next_obs = d["obs"], d["actions"], d["next_obs"]
        rewards, dones = d["rewards"], d["dones"]

        continues = np.zeros(len(obs), dtype=bool)
        continues[:-1] = np.all(next_obs[:-1] == obs[1:], axis=1)
        ended = dones[:, 0] == 1
        next_actions = np.zeros_like(actions)
        next_actions[:-1] = actions[1:]
        next_actions[ended] = 0.0  # never used: the target stops at a true end

        self.obs = torch.as_tensor(obs)
        self.actions = torch.as_tensor(actions)
        self.rewards = torch.as_tensor(rewards)
        self.next_obs = torch.as_tensor(next_obs)
        self.next_actions = torch.as_tensor(next_actions)
        self.dones = torch.as_tensor(dones)
        self.usable = torch.as_tensor(np.flatnonzero(ended | continues))
        self.obs_dim, self.act_dim = obs.shape[1], actions.shape[1]

    def rows(self, n: int, seed: int) -> torch.Tensor:
        """`n` usable rows, always the same ones for a given seed."""
        g = torch.Generator().manual_seed(seed)
        return self.usable[torch.randperm(len(self.usable), generator=g)[:n]]


def load_data(cfg: dict) -> Data:
    path = (HERE / cfg["data"]).resolve()
    if not path.exists():
        raise SystemExit(f"{path} is missing. Check `data` in config.yaml")
    return Data(path)


def test_points(data: Data, cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The fixed test points: row numbers, states, actions."""
    rows = data.rows(cfg["test"]["n_points"], cfg["test"]["point_seed"])
    return rows, data.obs[rows], data.actions[rows]


def new_critic(data: Data, cfg: dict, seed: int) -> QNetwork:
    """New critic number `seed`: freshly initialised, never trained."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return QNetwork(data.obs_dim, data.act_dim, cfg["network"]["hidden_dim"])


def load_critic(path, data: Data, cfg: dict) -> tuple[QNetwork, dict]:
    """A saved critic, and everything stored with it."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    q = QNetwork(data.obs_dim, data.act_dim, cfg["network"]["hidden_dim"])
    q.load_state_dict(saved["q"])
    return q, saved


# Files are written under another name first, so a stopped run never leaves half a file.
def save_torch(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    torch.save(obj, partial)
    os.replace(partial, path)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(partial, path)


if __name__ == "__main__":
    config = load_config()
    data = load_data(config)
    r = data.rewards[data.usable]
    print(f"{config['env']}: {len(data.obs)} rows, {len(data.usable)} usable, {int(data.dones.sum())} true ends; "
          f"reward mean {r.mean().item():.2f}, spread {r.std().item():.2f}, largest size {r.abs().max().item():.2f}")
