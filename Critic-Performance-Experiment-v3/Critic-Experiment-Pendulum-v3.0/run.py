"""The whole experiment (PLAN.md section 12). Finished work is skipped, so a stopped run can be started again.

    python run.py --prep
    python run.py --seed N --from <prep output>          (N = 0, 1, 2; can run at the same time)
    python run.py --baseline --from <prep output>        (can run at the same time as the seeds)
    python run.py --combine --from <all outputs>
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import analyze
import test
from data import HERE, load_config, load_critic, load_data, new_critic, save_torch
from edits import EDITS, apply_edit, check_edit
from train import checkpoint_path, train, train_reference

RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
began = time.time()


def say(*text) -> None:
    print(f"[{(time.time() - began) / 60:5.1f} min]", *text, flush=True)


def in_parallel(function, jobs: list[tuple]) -> list:
    """One process per CPU, one thread each."""
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    workers = max(1, min(os.cpu_count() or 1, len(jobs)))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done in as_completed([pool.submit(function, *job) for job in jobs]):
            results.append(done.result())
            if isinstance(results[-1], str):
                say(results[-1])
    return results


def test_all(specs: list[dict]) -> None:
    say(f"testing {len(specs)} critics")
    if specs:
        in_parallel(test.test_one, [(s,) for s in specs])


def collect(folders: list[str]) -> None:
    """Copy what earlier notebooks made into this folder."""
    wanted = [("t3_reference.pt", HERE / "data"), ("A?_seed*.pt", CHECKPOINTS), ("A?_seed*.diverged", CHECKPOINTS),
              ("A?_seed*.json", test.TESTS), ("new_seed*.json", test.TESTS), ("A?_seed*.csv", RESULTS / "train_logs")]
    for folder in folders:
        if not Path(folder).is_dir():
            raise SystemExit(f"--from: {folder} is not a folder")
        copied = 0
        for pattern, target in wanted:
            for found in Path(folder).rglob(pattern):
                if (target / found.name).exists():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(found, target / found.name)
                copied += 1
        say(f"copied {copied} files from {folder}")


def prep(cfg: dict) -> None:
    data = load_data(cfg)
    if len(data.usable) != cfg["expected_usable"]:
        raise SystemExit(f"{len(data.usable)} usable transitions, expected {cfg['expected_usable']}: wrong data file")
    say(f"{cfg['env']}: {len(data.usable)} usable transitions")
    say("making the T3 reference")
    train_reference(cfg["test"]["t3_reference_seed"], test.REFERENCE)
    say("InFeR:", ", ".join(f"{arm} beta {a['beta']:g} alpha {a['alpha']:g}"
                           for arm, a in cfg["arms"].items() if a["infer"]))
    say("prep done. Give this notebook's output to the others with --from")


def one_seed(cfg: dict, seed: int) -> None:
    if not test.REFERENCE.exists():
        raise SystemExit("add the prep output with --from")
    say(f"training the four arms of seed {seed}")
    in_parallel(train, [(arm, seed) for arm in cfg["arms"]])
    test_all(test.arm_specs(cfg, seed))
    say(f"seed {seed} done")


def baseline(cfg: dict) -> None:
    if not test.REFERENCE.exists():
        raise SystemExit("add the prep output with --from")
    test_all(test.baseline_specs(cfg))
    say("baselines done")


def build_edits(cfg: dict) -> None:
    """Edit new critics 10-12 towards A1's levels at its worst checkpoint."""
    rows = analyze.load_rows(test.TESTS)
    worst = analyze.worst_checkpoint(rows, cfg)
    levels = analyze.a1_levels(rows, cfg, worst)
    say(f"A1's worst checkpoint: {worst}. Levels:", {k: round(v, 3) for k, v in levels.items()})
    _, data, tasks = test.context()
    specs = []
    for seed in cfg["baseline"]["heldout_seeds"]:
        q = new_critic(data, cfg, seed)
        for name in EDITS:
            spec = {"id": f"edit_{name}_seed{seed}", "kind": "edit", "arm": "edit", "seed": seed, "updates": 0,
                    "rho": 1.0, "edit": name}
            edited, factors = apply_edit(name, q, levels, tasks.obs, tasks.actions, cfg)
            spec.update(check_edit(name, q, edited, levels, tasks.obs, tasks.actions, cfg))
            spec.update(factors=factors, levels=levels, worst_checkpoint=worst)
            save_torch({"q": edited.state_dict()}, test.EDIT_DIR / f"{spec['id']}.pt")
            say(spec["id"], factors, "ok" if spec["carried_out"] else f"NOT CARRIED OUT: {spec['failed']}")
            specs.append(spec)
    test_all(specs)


def combine(cfg: dict) -> None:
    missing = []
    for arm in cfg["arms"]:
        for seed in cfg["train"]["seeds"]:
            if (CHECKPOINTS / f"{arm}_seed{seed}.diverged").exists():
                continue
            for updates in cfg["train"]["checkpoints"]:
                if not (test.TESTS / f"{arm}_seed{seed}_{updates}.json").exists():
                    missing.append(f"{arm}_seed{seed}_{updates}")
    missing += [s["id"] for s in test.baseline_specs(cfg) if not (test.TESTS / f"{s['id']}.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} tests are missing (first: {missing[:5]}). Add those outputs with --from")
    build_edits(cfg)
    say("analysing")
    analyze.main()
    say("done. Results are in results/")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prep", action="store_true")
    mode.add_argument("--seed", type=int, choices=[0, 1, 2])
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--combine", action="store_true")
    p.add_argument("--from", dest="sources", nargs="+", default=[])
    a = p.parse_args()

    cfg = load_config()
    collect(a.sources)
    if a.prep:
        prep(cfg)
    elif a.baseline:
        baseline(cfg)
    elif a.combine:
        combine(cfg)
    else:
        one_seed(cfg, a.seed)


if __name__ == "__main__":
    main()
