"""Measures and tests one critic and saves the result"""
from __future__ import annotations

import time
from functools import lru_cache

import torch

from data import HERE, load_config, load_critic, load_data, new_critic, save_json
from edits import check_version, large_weights, new_output_layer, small_weights
from measures import basic_measures
from plasticity import Tasks
from train import checkpoint_path

CHECKPOINTS = HERE / "checkpoints"
EDIT_DIR = CHECKPOINTS / "edits"
TESTS = HERE / "results" / "tests"


@lru_cache(maxsize=1)
def context():
    cfg = load_config()
    torch.set_num_threads(cfg["threads"])
    data = load_data(cfg)
    return cfg, data, Tasks(data, cfg)


def build(spec: dict):
    """Builds the critic a spec names, with its checks if it is a changed copy."""
    # every critic is rebuilt from its spec, so a worker only needs the spec
    cfg, data, tasks = context()
    kind, seed = spec["kind"], spec["seed"]
    if kind in ("new", "unedited"):
        return new_critic(data, cfg, seed), {}
    if kind == "edit":
        return load_critic(EDIT_DIR / f"{spec['id']}.pt", data, cfg)[0], {}
    q = load_critic(checkpoint_path(CHECKPOINTS, spec["setup"], seed, spec["updates"]), data, cfg)[0]
    if kind == "trained":
        return q, {}
    if kind == "new_output_layer":
        return new_output_layer(q, data, cfg, seed), {}
    if kind == "small_weights":
        changed = small_weights(q, data, cfg, seed)
    else:
        changed = large_weights(q, data, cfg, seed, tasks.obs, tasks.actions)
    return changed, check_version(kind, q, changed, cfg, tasks.obs, tasks.actions)


def test_one(spec: dict):
    out = TESTS / f"{spec['id']}.json"
    if out.exists():
        return f"{spec['id']}: already tested"
    began = time.time()
    cfg, _, tasks = context()
    q, checks = build(spec)
    row = {**spec, **checks}
    row.update(basic_measures(q, tasks.obs, tasks.actions))
    row.update(tasks.score(q, spec["rho"]))
    save_json(row, out)
    return (f"{spec['id']}: score {row['score']:.3f}  (add_and_keep {row['keep_auc']:.3f}, "
            f"replace_pattern {row['replace_auc']:.3g}, lr {row['best_lr']:g}, {time.time() - began:.0f}s)")


def trained_specs(cfg: dict, seed: int):
    """Lists the critics tested for one seed: each checkpoint and its changed copies."""
    specs = []
    for setup, s in cfg["setups"].items():
        for updates in cfg["train"]["checkpoints"]:
            base = {"setup": setup, "seed": seed, "updates": updates, "rho": s["rho"]}
            if not checkpoint_path(CHECKPOINTS, setup, seed, updates).exists():
                continue  # the run diverged
            specs.append({"id": f"{setup}_seed{seed}_{updates}", "kind": "trained", **base})
            if updates in cfg["localize"]["checkpoints"]:
                kinds = ["new_output_layer"] + (["small_weights", "large_weights"] if setup == "plain" else [])
                specs += [{"id": f"{setup}_seed{seed}_{updates}_{kind}", "kind": kind, **base} for kind in kinds]
    return specs


def baseline_specs(cfg: dict):
    """The critics of the baseline notebook."""
    specs = [{"id": f"new_seed{s}_rho{rho:g}", "kind": "new", "setup": "new", "seed": s, "updates": 0, "rho": rho}
             for s in cfg["baseline"]["new_seeds"] for rho in cfg["test"]["rhos"]]
    specs += [{"id": f"new_seed{s}_unedited", "kind": "unedited", "setup": "new", "seed": s, "updates": 0, "rho": 1.0}
              for s in cfg["baseline"]["heldout_seeds"]]
    return specs
