"""Everything measured on a tested critic (PLAN.md section 7)."""
from __future__ import annotations

import torch
from torch.func import functional_call, grad, vmap

from networks import QNetwork


@torch.no_grad()
def hidden_features(q: QNetwork, obs: torch.Tensor, actions: torch.Tensor) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    q.features(obs, actions, activations=out)
    return out


def srank(features: torch.Tensor, eps: float) -> int:
    """Smallest number of singular values holding 1 - eps of their sum (v1's definition)."""
    s = torch.linalg.svdvals(features)
    if s.sum() <= 0:
        return 0
    k = int(torch.searchsorted(torch.cumsum(s, 0), (1 - eps) * s.sum()).item()) + 1
    return min(k, s.numel())


def entropy_rank(values: torch.Tensor) -> float:
    """Roy and Vetterli's effective rank: exp of the entropy of the values as shares of their sum."""
    v = values.clamp_min(0)
    if v.sum() <= 0:
        return 0.0
    p = v / v.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()).item())


def srank_of_layer2(q: QNetwork, obs: torch.Tensor, actions: torch.Tensor, eps: float) -> int:
    return srank(hidden_features(q, obs, actions)[1], eps)


@torch.no_grad()
def layer_norms(q: QNetwork) -> list[float]:
    """Size of [W, b] of each of the three layers."""
    return [torch.cat([l.weight.flatten(), l.bias]).norm().item() for l in (*q.trunk, q.head)]


@torch.no_grad()
def basic_measures(q: QNetwork, obs: torch.Tensor, actions: torch.Tensor, cfg: dict) -> dict:
    m = cfg["measure"]
    h1, h2 = hidden_features(q, obs, actions)
    values = q.head(h2)
    norms = layer_norms(q)
    row = {
        "norm_l1": norms[0], "norm_l2": norms[1], "norm_out": norms[2],
        "norm_total": sum(n * n for n in norms) ** 0.5,
        "feat1": h1.norm(dim=1).mean().item(), "feat2": h2.norm(dim=1).mean().item(),
        "mean_q": values.mean().item(), "std_q": values.std().item(), "mean_abs_q": values.abs().mean().item(),
    }
    for i, h in enumerate((h1, h2), start=1):
        row[f"srank{i}"] = srank(h, m["srank_eps"])
        row[f"erank{i}"] = entropy_rank(torch.linalg.svdvals(h))
        fire = (h > 0).float().mean(dim=0)
        size = h.abs().mean(dim=0)
        row[f"dead{i}"] = (fire == 0).float().mean().item()
        row[f"dormant{i}"] = (size / size.mean().clamp_min(1e-12) <= m["dormant_tau"]).float().mean().item()
        row[f"linearized{i}"] = (fire == 1).float().mean().item()
    return row


def ntk_matrix(q: torch.nn.Module, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """K = J J^T, J = gradient of each point's Q with respect to all parameters."""
    params = {k: v.detach() for k, v in q.named_parameters()}

    def one(p, o, a):
        return functional_call(q, p, (o.unsqueeze(0), a.unsqueeze(0))).squeeze()

    grads = vmap(grad(one), in_dims=(None, 0, 0))(params, obs, actions)
    k = 0
    for g in grads.values():
        j = g.reshape(len(obs), -1).double()
        k = k + j @ j.T
    return k


def ntk_measures(q: QNetwork, obs: torch.Tensor, actions: torch.Tensor, cfg: dict) -> dict:
    n = cfg["measure"]["ntk_points"]
    eig = torch.linalg.eigvalsh(ntk_matrix(q, obs[:n], actions[:n])).flip(0).clamp_min(0)
    return {
        "ntk_trace": eig.sum().item(), "ntk_max": eig[0].item(), "ntk_erank": entropy_rank(eig),
        "ntk_count": int((eig > 1e-3 * eig[0]).sum().item()),
        "ntk_eigenvalues": eig.tolist(),
    }
