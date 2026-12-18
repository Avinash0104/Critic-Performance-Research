"""The plasticity test is to see if a trained critic still learn something new.
A copy of the critic is trained to hit a new target, a random pattern over the states and actions. The score is how close it gets.
It compares the two cases where the critic has to keep its own predictions and learn the random pattern, or only learn the random pattern.
Together they whether a critic cannot learn, or is only held back by having to keep its old predictions."""

from __future__ import annotations

import copy
import math
import statistics

import torch
import torch.nn.functional as F

from data import Data, new_critic, test_points
from networks import QNetwork


class Tasks:
    """Holds the fixed parts of the plasticity tasks, made once per process."""

    def __init__(self, data: Data, cfg: dict):
        t = cfg["test"]
        self.data, self.cfg = data, cfg
        self.rows, self.obs, self.actions = test_points(data, cfg)
        n = t["task_points"]
        self.task_obs, self.task_actions = self.obs[:n], self.actions[:n]
        with torch.no_grad():
            def out(seed):
                return new_critic(data, cfg, seed)(self.task_obs, self.task_actions)

            self.v = out(t["keep_seed"])
            w = out(t["replace_seed"])
            self.w = (w - w.mean()) / w.std()  # standardized, so the replace pattern has mean 0 and standard deviation 1

    def draws(self):
        """The batches of test points, the same for every critic and both tasks."""
        t = self.cfg["test"]
        # the same batches for every critic, so scores differ only because of the critic
        g = torch.Generator().manual_seed(t["batch_seed"])
        for _ in range(t["steps"]):
            yield torch.randint(0, len(self.task_obs), (t["batch_size"],), generator=g)

    def run(self, q0: QNetwork, goal: torch.Tensor, lr: float):
        """Regression of a copy of the critic to a fixed goal."""
        q = copy.deepcopy(q0)
        optimizer = torch.optim.Adam(q.parameters(), lr=lr)

        def step(i):
            return F.mse_loss(q(self.task_obs[i], self.task_actions[i]), goal[i])

        return self.loop(q, optimizer, step, goal)

    def loop(self, q, optimizer, loss_of, goal):
        t = self.cfg["test"]

        def error():
            with torch.no_grad():
                return F.mse_loss(q(self.task_obs, self.task_actions), goal).item()

        start = error()
        curve = {}
        for step, batch in enumerate(self.draws(), start=1):
            optimizer.zero_grad()
            loss_of(batch).backward()
            optimizer.step()
            if step % t["record_every"] == 0:
                # error relative to the starting error, so critics with different start errors compare
                curve[step] = error() / start if start > 0 else math.inf
        values = list(curve.values())
        low, high = t["final_window"]
        finite = all(math.isfinite(v) for v in values)
        # auc is the average relative error over training and final is the median in the last window
        out = {
            "auc": sum(values) / len(values) if finite else math.inf,
            "final": statistics.median([e for s, e in curve.items() if low <= s <= high]) if finite else math.inf,
            "start_error": start,
        }
        return out

    def score(self, q: QNetwork, rho: float):
        """Runs both tasks on one critic and finds the score at its best learning rate."""
        t = self.cfg["test"]
        with torch.no_grad():
            q0 = q(self.task_obs, self.task_actions)
        # the pattern to add is a rough function of a fixed random network
        rough = torch.sin(t["keep_scale"] * self.v)
        by_lr = {lr: self.run(q, q0 + rho * rough, lr) for lr in t["learning_rates"]}
        # best learning rate by the final error on add_and_keep
        best = min(t["learning_rates"], key=lambda lr: by_lr[lr]["final"])

        # for replace_pattern, the target ignores the critic's own predictions except for their mean
        tasks = {"keep": by_lr[best], "replace": self.run(q, q0.mean() + rho * self.w, best)}
        # full-size pattern: scale-held critics may win only because their tasks are small
        full = tasks["keep"] if rho == 1.0 else self.run(q, q0 + rough, best)

        row = {"best_lr": best, "score": tasks["keep"]["final"]}
        for name, r in tasks.items():
            row[f"{name}_auc"], row[f"{name}_final"] = r["auc"], r["final"]
            row[f"{name}_start_error"] = r["start_error"]
        row["keep_full_size_final"] = full["final"]
        row["keep_final_by_lr"] = {f"{lr:g}": r["final"] for lr, r in by_lr.items()}
        return row
