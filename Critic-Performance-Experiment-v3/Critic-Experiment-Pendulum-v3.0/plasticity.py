"""The plasticity test (PLAN.md section 6): tasks T1-T4, learning-rate choice; the score is T2.

Every test works on a copy of the critic with a fresh Adam.
"""
from __future__ import annotations

import copy
import math
import statistics

import torch
import torch.nn.functional as F

from data import Data, new_critic, test_points
from networks import QNetwork, soft_update


def lr_name(lr: float) -> str:
    return f"{lr:g}"


class Tasks:
    """The fixed parts of the tasks: made once per process, the same for every critic."""

    def __init__(self, data: Data, cfg: dict, reference: torch.Tensor):
        t = cfg["test"]
        self.data, self.cfg = data, cfg
        # obs/actions: the points everything is measured on. The tasks use the first `task_points` of them.
        self.rows, self.obs, self.actions = test_points(data, cfg)
        n = t["task_points"]
        self.task_obs, self.task_actions = self.obs[:n], self.actions[:n]
        self.reference = reference[:n]
        with torch.no_grad():
            def out(seed):
                return new_critic(data, cfg, seed)(self.task_obs, self.task_actions)

            def standard(x):
                return (x - x.mean()) / x.std()

            self.u = standard(out(t["t1_seed"]))
            self.v = out(t["t2_seed"])
            self.w = standard(out(t["t4_seed"]))
        from train import made_up_reward
        self.b = made_up_reward(data, cfg)

    def draws(self):
        """The batches of test points, the same for every critic and every task."""
        t = self.cfg["test"]
        g = torch.Generator().manual_seed(t["batch_seed"])
        for _ in range(t["steps"]):
            yield torch.randint(0, len(self.task_obs), (t["batch_size"],), generator=g)

    def run(self, q0: QNetwork, goal: torch.Tensor, lr: float) -> dict:
        """Regression to a fixed goal (T1, T2, T4)."""
        q = copy.deepcopy(q0)
        optimizer = torch.optim.Adam(q.parameters(), lr=lr)

        def step(i):
            return F.mse_loss(q(self.task_obs[i], self.task_actions[i]), goal[i])

        return self._loop(q, optimizer, step, goal, self.draws())

    def run_td(self, q0: QNetwork, rho: float, lr: float) -> dict:
        """T3: TD learning on the whole usable data with reward rho*(r + b), scored against rho*Q_ref."""
        d, t, train = self.data, self.cfg["test"], self.cfg["train"]
        q = copy.deepcopy(q0)
        target = copy.deepcopy(q0)
        optimizer = torch.optim.Adam(q.parameters(), lr=lr)
        rewards = rho * (d.rewards + self.b)
        g = torch.Generator().manual_seed(t["batch_seed"])

        def draws():
            for _ in range(t["steps"]):
                yield d.usable[torch.randint(0, len(d.usable), (t["batch_size"],), generator=g)]

        def step(rows):
            with torch.no_grad():
                bootstrap = target(d.next_obs[rows], d.next_actions[rows])
                goal = rewards[rows] + train["gamma"] * (1.0 - d.dones[rows]) * bootstrap
            return F.mse_loss(q(d.obs[rows], d.actions[rows]), goal)

        return self._loop(q, optimizer, step, rho * self.reference, draws(),
                          after=lambda: soft_update(target, q, train["tau"]))

    def _loop(self, q, optimizer, loss_of, goal, draws, after=None) -> dict:
        t = self.cfg["test"]

        def error():
            with torch.no_grad():
                return F.mse_loss(q(self.task_obs, self.task_actions), goal).item()

        start = error()
        curve = {}
        for step, batch in enumerate(draws, start=1):
            optimizer.zero_grad()
            loss_of(batch).backward()
            optimizer.step()
            if after:
                after()
            if step % t["record_every"] == 0:
                curve[step] = error() / start if start > 0 else math.inf
        values = list(curve.values())
        low, high = t["final_window"]
        finite = all(math.isfinite(v) for v in values)
        out = {
            "auc": sum(values) / len(values) if finite else math.inf,
            "final": statistics.median([e for s, e in curve.items() if low <= s <= high]) if finite else math.inf,
            "start_error": start,
        }
        return out

    def elr(self, q0: QNetwork, goal: torch.Tensor) -> list[float]:
        """How much each layer moves per step, over the first steps of T1 at a fixed learning rate."""
        m = self.cfg["measure"]
        q = copy.deepcopy(q0)
        optimizer = torch.optim.Adam(q.parameters(), lr=m["elr_lr"])
        moves = []
        for step, i in enumerate(self.draws(), start=1):
            before = [p.detach().clone() for p in q.parameters()]
            optimizer.zero_grad()
            F.mse_loss(q(self.task_obs[i], self.task_actions[i]), goal[i]).backward()
            optimizer.step()
            moves.append(_relative_change(before, list(q.parameters())))
            if step == m["elr_steps"]:
                break
        return [sum(column) / len(column) for column in zip(*moves)]

    def score(self, q: QNetwork, rho: float) -> dict:
        """All tasks on one critic. The score is T2's final error at T2's own best learning rate."""
        t = self.cfg["test"]
        with torch.no_grad():
            q0 = q(self.task_obs, self.task_actions)
        rough = torch.sin(t["t2_scale"] * self.v)
        by_lr = {lr: self.run(q, q0 + rho * rough, lr) for lr in t["learning_rates"]}
        best = min(t["learning_rates"], key=lambda lr: by_lr[lr]["final"])

        tasks = {
            "t1": self.run(q, q0 + rho * self.u, best),
            "t2": by_lr[best],
            "t3": self.run_td(q, rho, best),
            "t4": self.run(q, q0.mean() + rho * self.w, best),
        }
        # T2 at an absolute size, to see whether scale-held critics win only because their tasks are small
        absolute = tasks["t2"] if rho == 1.0 else self.run(q, q0 + rough, best)

        row = {"best_lr": best, "score": tasks["t2"]["final"]}
        for name, r in tasks.items():
            row[f"{name}_auc"], row[f"{name}_final"] = r["auc"], r["final"]
            row[f"{name}_start_error"] = r["start_error"]
        row["t2_abs_final"] = absolute["final"]
        row["t2_final_by_lr"] = {lr_name(lr): r["final"] for lr, r in by_lr.items()}
        row["elr_l1"], row["elr_l2"], row["elr_out"], row["elr"] = self.elr(q, q0 + rho * self.u)
        return row


def _relative_change(before: list[torch.Tensor], after: list[torch.Tensor]) -> list[float]:
    """|change| / |size| of each layer's [W, b], and of all parameters together."""
    out, all_change, all_size = [], 0.0, 0.0
    for i in range(0, len(before), 2):
        change = sum((after[j].detach() - before[j]).pow(2).sum().item() for j in (i, i + 1))
        size = sum(before[j].pow(2).sum().item() for j in (i, i + 1))
        out.append((change / size) ** 0.5)
        all_change, all_size = all_change + change, all_size + size
    out.append((all_change / all_size) ** 0.5)
    return out
