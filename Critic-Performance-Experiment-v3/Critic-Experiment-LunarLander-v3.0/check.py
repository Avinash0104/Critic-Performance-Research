"""Stage 0 (PLAN.md section 13): run before the full run. Writes results/stage0/report.txt.

    python check.py
"""
from __future__ import annotations

import csv
import glob
import os
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import test
from data import HERE, load_config, load_critic, load_data, new_critic, test_points
from edits import apply_edit, head_reset
from measures import basic_measures, ntk_matrix, srank_of_layer2
from networks import QNetwork
from plasticity import Tasks
from train import Trainer, arm_setup, checkpoint_path, hidden_norms, train, train_reference

REPORT = HERE / "results" / "stage0" / "report.txt"
CHECK_REFERENCE = HERE / "data" / "t3_reference_check.pt"
lines: list[str] = []
failed: list[int] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    lines.append(text)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def result(number: int, passed: bool, text: str) -> None:
    say(f"{number:2d}. {'PASS' if passed else 'FAIL'}  {text}")
    if not passed:
        failed.append(number)


def same_weights(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def trial(arm: str, seed: int, updates: int, folder: str) -> None:
    """One training run in a throwaway folder."""
    train(arm, seed, updates, Path(folder), Path(folder))


def main() -> None:
    cfg = load_config()
    torch.set_num_threads(cfg["threads"])
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    data = load_data(cfg)
    _, obs, actions = test_points(data, cfg)
    eps = cfg["measure"]["srank_eps"]
    say(f"Stage 0: {cfg['env']}  ({time.strftime('%Y-%m-%d %H:%M')})")

    result(1, len(data.usable) == cfg["expected_usable"], f"{len(data.usable)} usable transitions")

    seeds = (cfg["test"]["t3_reference_seed"], cfg["test"]["t3_check_seed"])
    with ProcessPoolExecutor(max_workers=2) as pool:
        for job in [pool.submit(train_reference, seeds[0], test.REFERENCE),
                    pool.submit(train_reference, seeds[1], CHECK_REFERENCE)]:
            job.result()

    with tempfile.TemporaryDirectory() as tmp:
        one, two, three = (Path(tmp) / n for n in ("one", "two", "three"))
        trial("A4", 0, 1000, one)
        trial("A4", 0, 1000, two)
        trial("A4", 0, 500, three)
        trial("A4", 0, 1000, three)  # stopped at 500 and resumed
        ends = [torch.load(checkpoint_path(f, "A4", 0, 1000), weights_only=True) for f in (one, two, three)]
        again = all(same_weights(ends[0][k], ends[1][k]) for k in ("q", "target", "heads"))
        resumed = all(same_weights(ends[0][k], ends[2][k]) for k in ("q", "target", "heads"))
        result(2, again and resumed, f"same seed twice identical: {again}; stopped and resumed identical: {resumed}")

        rho, do_project, infer = arm_setup(cfg, "A4")
        trainer = Trainer(data, cfg, 0, rho, do_project, infer, data.rewards)
        for _ in range(100):
            trainer.update()
        error = max(abs(now / start - 1) for now, start in zip(hidden_norms(trainer.q), trainer.start_norms))
        result(3, error < 1e-6, f"hidden [W, b] norms after 100 updates: largest relative error {error:.1e}")

        # Check 4, and a look at what InFeR does by 10,000 updates (seed 99, used nowhere else).
        arms = ("A1", "A3", "A4")
        folders = {arm: Path(tmp) / f"infer_{arm}" for arm in arms}
        with ProcessPoolExecutor(max_workers=3) as pool:
            for job in [pool.submit(trial, arm, 99, 10000, str(folders[arm])) for arm in arms]:
                job.result()
        logs = {}
        for arm in arms:
            with open(folders[arm] / f"{arm}_seed99.csv", newline="") as handle:
                logs[arm] = list(csv.DictReader(handle))
        first, at_2000 = (float(logs["A3"][i]["infer_loss"]) for i in (0, 3))
        saved = torch.load(checkpoint_path(folders["A3"], "A3", 99, 10000), weights_only=True)
        clean = all(k.startswith(("trunk.", "head.")) for k in saved["q"])
        result(4, at_2000 < first and clean, f"InFeR loss {first:.3g} (first 500 updates), {at_2000:.3g} (by 2000); "
                                             f"heads kept out of the tested network: {clean}")
        new_srank = statistics.fmean(srank_of_layer2(new_critic(data, cfg, s), obs, actions, eps) for s in range(10))
        say(f"    information, seed 99 at 10000 updates (new critics' SRank {new_srank:.0f}):")
        for arm in arms:
            last = logs[arm][-1]
            ratio = float(last["td_loss_over_rho2"]) / float(logs["A1"][-1]["td_loss_over_rho2"])
            say(f"      {arm}: SRank {last['srank2']}, TD loss/rho^2 {float(last['td_loss_over_rho2']):.3g} "
                f"({ratio:.2f}x A1), mean |Q| {float(last['mean_abs_q']):.3g}")

    q = new_critic(data, cfg, 0)
    now = basic_measures(q, obs, actions, cfg)
    levels = {"feat1": 4 * now["feat1"], "feat2": 4 * now["feat2"], "std_q": 5 * now["std_q"],
              "srank2": round(0.5 * now["srank2"]), "norm_out": 3 * now["norm_out"]}
    notes, ok = [], True
    with torch.no_grad():
        before = q(obs, actions)
        for name in ("B1", "B2", "B3", "B4"):
            edited, factors = apply_edit(name, q, levels, obs, actions, cfg)
            after = edited(obs, actions)
            measured = basic_measures(edited, obs, actions, cfg)
            if name in ("B1", "B4"):
                difference = ((after - before).abs().max() / before.abs().max()).item()
                ok &= difference < 1e-5
                notes.append(f"{name} output change {difference:.1e}")
            if name == "B2":
                wanted = factors["k"] * before
                difference = ((after - wanted).abs().max() / wanted.abs().max()).item()
                ok &= difference < 1e-5
                notes.append(f"B2 is k times the output to {difference:.1e}")
            if name == "B3":
                ok &= abs(measured["srank2"] / levels["srank2"] - 1) <= 0.10
                notes.append(f"B3 SRank {measured['srank2']} for {levels['srank2']} (rank {factors['r']})")
            if name == "B4":
                ok &= abs(measured["norm_out"] / levels["norm_out"] - 1) <= 0.10
                notes.append(f"B4 output norm {measured['norm_out']:.3f} for {levels['norm_out']:.3f}")
    result(5, ok, "; ".join(notes))

    refs = [torch.load(p, weights_only=True)["outputs"].flatten() for p in (test.REFERENCE, CHECK_REFERENCE)]
    corr = torch.corrcoef(torch.stack(refs))[0, 1].item()
    rel = ((refs[0] - refs[1]).pow(2).mean() / refs[0].var()).item()
    result(6, corr > 0.99 and rel < 0.01, f"two T3 references: correlation {corr:.4f}, relative MSE {rel:.2%}")

    tasks = Tasks(data, cfg, refs[0].reshape(-1, 1))
    began = time.time()
    new_scores = [tasks.score(new_critic(data, cfg, s), 1.0) for s in range(3)]
    seconds = (time.time() - began) / 3
    old = [load_critic(p, data, cfg)[0] for p in sorted(glob.glob(str(HERE / cfg["old_critics"])))]
    old_scores = [tasks.score(o, 1.0) for o in old]
    scores = [r["score"] for r in new_scores]
    if old_scores:
        passed = max(scores) <= 1.5 * min(scores) and min(r["score"] for r in old_scores) > max(scores)
        result(7, passed, "new critics " + ", ".join(f"{s:.3f}" for s in scores) + "; v2's 100k critics "
               + ", ".join(f"{r['score']:.3f}" for r in old_scores))
    else:
        result(7, False, f"no old critics found at {cfg['old_critics']}")
    say("    information, AUC per task, and the score:")
    for label, group in (("new", new_scores), ("v2 100k", old_scores)):
        for r in group:
            say(f"      {label:7s} score {r['score']:.3f}  t1 {r['t1_auc']:.3f}  t2 {r['t2_auc']:.3f}  t3 {r['t3_auc']:.3f}  "
                f"t4 {r['t4_auc']:.3g}  lr {r['best_lr']:g}  step-0 error: t3 {r['t3_start_error']:.3g}, "
                f"t4 {r['t4_start_error']:.3g}")

    bigger, _ = apply_edit("B1", q, levels, obs, actions, cfg)
    def elr(critic):
        with torch.no_grad():
            q0 = critic(tasks.task_obs, tasks.task_actions)
        return tasks.elr(critic, q0 + tasks.u)[3]

    plain_elr, big_elr = elr(q), elr(bigger)
    result(8, big_elr < plain_elr, f"effective learning rate {plain_elr:.2e} unedited, {big_elr:.2e} with features x4")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        small = QNetwork(data.obs_dim, data.act_dim, 8).double()
    o, a = obs[:12].double(), actions[:12].double()
    exact = ntk_matrix(small, o, a)
    columns, h = [], 1e-6
    with torch.no_grad():
        for p in small.parameters():
            for i in range(p.numel()):
                keep = p.view(-1)[i].item()
                p.view(-1)[i] = keep + h
                up = small(o, a)
                p.view(-1)[i] = keep - h
                down = small(o, a)
                p.view(-1)[i] = keep
                columns.append(((up - down) / (2 * h)).flatten())
    j = torch.stack(columns, dim=1)
    rel = ((exact - j @ j.T).norm() / exact.norm()).item()
    result(9, rel < 1e-3, f"NTK against finite differences: relative error {rel:.1e}")

    reset = head_reset(q, data, cfg, 1)
    fresh = new_critic(data, cfg, cfg["localize"]["head_seed_offset"] + 1)
    result(10, same_weights(reset.trunk.state_dict(), q.trunk.state_dict())
           and same_weights(reset.head.state_dict(), fresh.head.state_dict()),
           "the reset keeps the hidden layers; its output layer is new critic 3001's")

    t4 = [r["t4_auc"] for r in new_scores]
    off = 0.0
    with torch.no_grad():
        for s, r in enumerate(new_scores):
            q0 = new_critic(data, cfg, s)(obs, actions)
            q0 = q0[: cfg["test"]["task_points"]]
            goal = q0.mean() + tasks.w
            off = max(off, abs(r["t4_start_error"] / (q0 - goal).var(correction=0).item() - 1))
    result(11, max(t4) <= 1.5 * min(t4) and off < 1e-4,
           "T4 AUC " + ", ".join(f"{v:.3f}" for v in t4) + f"; step-0 error equals the variance to {off:.1e}")

    times = []
    for arm in cfg["arms"]:
        rho, do_project, infer = arm_setup(cfg, arm)
        trainer = Trainer(data, cfg, 0, rho, do_project, infer, data.rewards)
        began = time.time()
        for _ in range(300):
            trainer.update()
        times.append(f"{arm} {(time.time() - began) / 300 * 1000:.2f} ms")
    result(12, seconds < 240, f"one test (T1-T4) {seconds:.0f} s; per training update: " + ", ".join(times))

    say()
    say("All checks passed." if not failed else f"FAILED checks: {failed}")


if __name__ == "__main__":
    main()
