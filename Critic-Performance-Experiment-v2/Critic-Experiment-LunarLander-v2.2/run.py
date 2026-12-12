"""v2.2 (LunarLander): one seed per run, so seeds can run in parallel, then one combine run.

    python run.py --seed 0          # also --seed 1 and --seed 2, each in its own notebook
    python run.py --combine         # after all three: new critics, analysis, pushes, probes

    --from FOLDER [FOLDER ...]      # first copy in the files of earlier runs found under these folders
    --updates 250000                # with --seed: train longer (only if --combine asks for it)

Safe to start again after a stop: finished training, tests and pushes are skipped.
Results: results/summary.md, results/tests.csv, results/plots/, results/probes.csv.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import analyze
from data import HERE, load_config
from train import CHECKPOINTS, checkpoint_path

ENV = "lunarlander"
RESULTS = HERE / "results"
began = time.time()


def run(*args: str, allowed: tuple = (0,)) -> int:
    print(f"\n>>> python {' '.join(args)}   [{(time.time() - began) / 60:.0f} min]", flush=True)
    code = subprocess.run([sys.executable, "-u", *args], cwd=HERE).returncode
    if code not in allowed:
        raise SystemExit(f"python {' '.join(args)} stopped with code {code}")
    return code


def collect(folders: list[str]) -> None:
    """Copy checkpoints, test results and training logs of earlier runs into this folder."""
    wanted = [
        (f"{ENV}_plain_seed*.pt", CHECKPOINTS),
        (f"{ENV}_plain_seed*.diverged", CHECKPOINTS),
        (f"{ENV}_*.json", RESULTS / "tests"),
        (f"{ENV}_plain_seed*.csv", RESULTS / "train_logs"),
    ]
    for folder in folders:
        if not Path(folder).is_dir():
            raise SystemExit(f"--from: {folder} is not a folder")
        copied = 0
        for pattern, target in wanted:
            for found in Path(folder).rglob(pattern):
                # pushed critics ("__" in the name) are rebuilt and tested by --combine itself
                if "__" in found.name or (target / found.name).exists():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(found, target / found.name)
                copied += 1
        print(f"copied {copied} files from {folder}")


def train_seed(seed: int, updates: int) -> None:
    if checkpoint_path(CHECKPOINTS, ENV, "plain", seed, updates).exists():
        print(f"seed {seed}: already trained to {updates}")
    elif (CHECKPOINTS / f"{ENV}_plain_seed{seed}.diverged").exists():
        print(f"seed {seed}: diverged earlier, left out")
    else:
        resume = ["--resume"] if any(CHECKPOINTS.glob(f"{ENV}_plain_seed{seed}_*.pt")) else []
        run("train.py", "--env", ENV, "--seed", str(seed), "--updates", str(updates), *resume, allowed=(0, 3))


def one_seed(seed: int, updates: int) -> None:
    train_seed(seed, updates)
    if any(CHECKPOINTS.glob(f"{ENV}_plain_seed{seed}_*.pt")):
        run("test.py", "--env", ENV, "--critics", f"checkpoints/{ENV}_plain_seed{seed}_*.pt")
    print(f"\nSeed {seed} done in {(time.time() - began) / 60:.0f} min. Keep this run's output, "
          "then use --combine once all three seeds are done.")


def combine(cfg: dict) -> None:
    missing = [s for s in cfg["train"]["seeds"]
               if not checkpoint_path(CHECKPOINTS, ENV, "plain", s, cfg["train"]["updates"]).exists()
               and not (CHECKPOINTS / f"{ENV}_plain_seed{s}.diverged").exists()]
    if missing:
        raise SystemExit(f"seeds {missing} are not finished here. Add their outputs with --from.")

    new = [str(s) for s in range(cfg["lost_plasticity"]["n_new_critics"])]
    run("test.py", "--env", ENV, "--new", *new)
    run("test.py", "--env", ENV, "--critics", f"checkpoints/{ENV}_plain_seed*.pt")  # skips tested ones
    run("analyze.py")

    worst = analyze.worst_learners(analyze.load_rows(RESULTS / "tests"), ENV, cfg)
    if not worst:
        extended = cfg["train"]["extended_updates"]
        longest = all(checkpoint_path(CHECKPOINTS, ENV, "plain", s, extended).exists()
                      for s in cfg["train"]["seeds"])
        print("\nNo critic has lost plasticity. "
              + ("Already at the longer length: stop here, as the plan says." if longest else
                 f"As the plan says, train each seed on: python run.py --seed N --updates {extended}, "
                 "then --combine again."))
    else:
        print("\nWorst learners:", *[f"seed {r['seed']} at {r['updates']} updates (score {r['score']:.3f})"
                                     for r in worst])
        if not any((CHECKPOINTS / "pushed" / ENV).glob("*.pt")):
            run("push.py", "--env", ENV)
        run("test.py", "--env", ENV, "--critics", f"checkpoints/pushed/{ENV}/*.pt")
        run("analyze.py")
    run("probes.py")
    print(f"\nDone in {(time.time() - began) / 3600:.1f} h. Results are in results/")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=[0, 1, 2])
    mode.add_argument("--combine", action="store_true")
    p.add_argument("--from", dest="sources", nargs="+", default=[])
    p.add_argument("--updates", type=int)
    a = p.parse_args()

    cfg = load_config()
    collect(a.sources)
    if a.combine:
        combine(cfg)
    else:
        one_seed(a.seed, a.updates or cfg["train"]["updates"])


if __name__ == "__main__":
    main()
