"""Measure and test one critic -> results/tests/<id>.json.

A critic is named by a spec: {"id", "kind", "arm", "seed", "updates", "rho"}.
    kind: arm (saved checkpoint), reset (checkpoint with a new output layer),
          new (baseline), heldout, edit (built by the combine step)
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import torch

from data import HERE, load_config, load_critic, load_data, new_critic, save_json
from edits import head_reset
from measures import basic_measures, ntk_measures
from plasticity import Tasks
from train import checkpoint_path

CHECKPOINTS = HERE / "checkpoints"
EDIT_DIR = CHECKPOINTS / "edits"
TESTS = HERE / "results" / "tests"
REFERENCE = HERE / "data" / "t3_reference.pt"


@lru_cache(maxsize=1)
def context():
    cfg = load_config()
    torch.set_num_threads(cfg["threads"])
    data = load_data(cfg)
    if not REFERENCE.exists():
        raise SystemExit(f"{REFERENCE} is missing: run python run.py --prep, or add its output with --from")
    reference = torch.load(REFERENCE, weights_only=True)["outputs"]
    return cfg, data, Tasks(data, cfg, reference)


def build(spec: dict):
    cfg, data, _ = context()
    kind, seed = spec["kind"], spec["seed"]
    if kind in ("new", "heldout"):
        return new_critic(data, cfg, seed)
    if kind == "edit":
        return load_critic(EDIT_DIR / f"{spec['id']}.pt", data, cfg)[0]
    q = load_critic(checkpoint_path(CHECKPOINTS, spec["arm"], seed, spec["updates"]), data, cfg)[0]
    return head_reset(q, data, cfg, seed) if kind == "reset" else q


def test_one(spec: dict) -> str:
    out = TESTS / f"{spec['id']}.json"
    if out.exists():
        return f"{spec['id']}: already tested"
    began = time.time()
    cfg, _, tasks = context()
    q = build(spec)
    row = dict(spec)
    row.update(basic_measures(q, tasks.obs, tasks.actions, cfg))
    row.update(ntk_measures(q, tasks.obs, tasks.actions, cfg))
    row.update(tasks.score(q, spec["rho"]))
    save_json(row, out)
    return (f"{spec['id']}: score {row['score']:.3f}  (t1 {row['t1_auc']:.3f}, t2 {row['t2_auc']:.3f}, "
            f"t3 {row['t3_auc']:.3f}, t4 {row['t4_auc']:.3g}, lr {row['best_lr']:g}, {time.time() - began:.0f}s)")


# ---- which critics there are ----

def arm_specs(cfg: dict, seed: int) -> list[dict]:
    """The 36 critics of one seed notebook: 28 checkpoints and 8 output-layer resets."""
    specs = []
    for arm, a in cfg["arms"].items():
        for updates in cfg["train"]["checkpoints"]:
            base = {"arm": arm, "seed": seed, "updates": updates, "rho": a["rho"]}
            if not checkpoint_path(CHECKPOINTS, arm, seed, updates).exists():
                continue  # the run diverged
            specs.append({"id": f"{arm}_seed{seed}_{updates}", "kind": "arm", **base})
            if updates in cfg["localize"]["checkpoints"]:
                specs.append({"id": f"{arm}_seed{seed}_{updates}_headreset", "kind": "reset", **base})
    return specs


def baseline_specs(cfg: dict) -> list[dict]:
    """The 23 critics of the baseline notebook."""
    specs = [{"id": f"new_seed{s}_rho{rho:g}", "kind": "new", "arm": "new", "seed": s, "updates": 0, "rho": rho}
             for s in cfg["baseline"]["new_seeds"] for rho in cfg["test"]["rhos"]]
    specs += [{"id": f"new_seed{s}_heldout", "kind": "heldout", "arm": "new", "seed": s, "updates": 0, "rho": 1.0}
              for s in cfg["baseline"]["heldout_seeds"]]
    return specs
