"""The config file and the offline dataset.

    python data.py        # describe the dataset
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ENVS = ("lunarlander",)


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))


class Data:
    """One offline dataset as tensors.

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


def data_file(env: str, cfg: dict) -> Path:
    return (HERE / cfg["envs"][env]["data"]).resolve()


def load_data(env: str, cfg: dict) -> Data:
    path = data_file(env, cfg)
    if not path.exists():
        raise SystemExit(f"{path} is missing. Check the path in config.yaml")
    return Data(path)


def describe(env: str, data: Data) -> str:
    r = data.rewards[data.usable]
    return (f"{env}: {len(data.obs)} rows, {len(data.usable)} usable, {int(data.dones.sum())} true ends; "
            f"reward mean {r.mean().item():.2f}, spread {r.std().item():.2f}, "
            f"largest size {r.abs().max().item():.2f}")


if __name__ == "__main__":
    config = load_config()
    for name in ENVS:
        print(describe(name, load_data(name, config)))
