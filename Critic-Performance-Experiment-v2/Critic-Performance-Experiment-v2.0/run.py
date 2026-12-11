"""Run the whole experiment, one step after the other (PLAN.md section 11).

    python run.py

1. Train the plain critics, one seed after the other.
2. Test the 10 new critics and every saved critic, then write the tables and plots.
3. If no critic has lost plasticity, train the same runs longer and test again.
   If still none has, stop and report that.
4. Otherwise build the pushed critics from the worst learners, test them, and write the results.

Safe to start again after a stop: finished training, tests and pushes are skipped.
Results: results/summary.md, results/tests.csv, results/plots/.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import analyze
from data import HERE, load_config
from train import CHECKPOINTS, checkpoint_path

ENV = "pendulum"
began = time.time()


def run(*args: str, allowed: tuple = (0,)) -> int:
    print(f"\n>>> python {' '.join(args)}   [{(time.time() - began) / 60:.0f} min]", flush=True)
    code = subprocess.run([sys.executable, *args], cwd=HERE).returncode
    if code not in allowed:
        raise SystemExit(f"python {' '.join(args)} stopped with code {code}")
    return code


def train_all(cfg: dict, updates: int) -> None:
    for seed in cfg["train"]["seeds"]:
        if checkpoint_path(CHECKPOINTS, ENV, "plain", seed, updates).exists():
            print(f"seed {seed}: already trained to {updates}")
        elif (CHECKPOINTS / f"{ENV}_plain_seed{seed}.diverged").exists():
            print(f"seed {seed}: diverged earlier, left out")
        else:
            resume = ["--resume"] if any(CHECKPOINTS.glob(f"{ENV}_plain_seed{seed}_*.pt")) else []
            run("train.py", "--env", ENV, "--seed", str(seed), "--updates", str(updates), *resume, allowed=(0, 3))


def test_all(cfg: dict) -> None:
    new = [str(s) for s in range(cfg["lost_plasticity"]["n_new_critics"])]
    run("test.py", "--env", ENV, "--new", *new)
    run("test.py", "--env", ENV, "--critics", f"checkpoints/{ENV}_plain_seed*.pt")
    run("analyze.py")


def worst_learners(cfg: dict) -> list[dict]:
    return analyze.worst_learners(analyze.load_rows(HERE / "results" / "tests"), ENV, cfg)


def main() -> None:
    cfg = load_config()
    t = cfg["train"]

    train_all(cfg, t["updates"])
    test_all(cfg)
    worst = worst_learners(cfg)

    if not worst:
        print(f"\nNo critic has lost plasticity at {t['updates']} updates: training on to {t['extended_updates']}.")
        train_all(cfg, t["extended_updates"])
        test_all(cfg)
        worst = worst_learners(cfg)
        if not worst:
            print("\nStill no critic has lost plasticity. Stopping here, as the plan says: "
                  "there is nothing to match the pushes to. Results are in results/summary.md.")
            return

    print("\nWorst learners:", *[f"seed {r['seed']} at {r['updates']} updates (score {r['score']:.3f})" for r in worst])
    if not any((CHECKPOINTS / "pushed" / ENV).glob("*.pt")):
        run("push.py", "--env", ENV)
    run("test.py", "--env", ENV, "--critics", f"checkpoints/pushed/{ENV}/*.pt")
    run("analyze.py")
    print(f"\nDone in {(time.time() - began) / 3600:.1f} h. Results: results/summary.md, results/tests.csv, results/plots/")


if __name__ == "__main__":
    main()
