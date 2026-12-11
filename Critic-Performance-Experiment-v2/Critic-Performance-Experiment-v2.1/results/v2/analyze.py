"""Tables, the watch test, the push results and the conclusions (PLAN.md sections 8-11).

    python analyze.py

Reads results/tests/*.json and writes results/tests.csv and results/summary.md.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
from pathlib import Path

from scipy.stats import spearmanr

from data import ENVS, HERE, load_config

TRAINED = ("plain",)
# diagnostic: (direction it moves when plasticity is lost, push that changes it)
DIAGNOSTICS = {
    "dead": (+1, "A"), "dormant": (+1, "A"), "fau": (-1, "A"),
    "linearized": (+1, "B"), "unevenness": (+1, "C"),
    "weight_norm": (+1, "D"), "srank": (-1, "E"),
}


def diverged_runs(ckpt_dir: Path) -> set[tuple]:
    runs = set()
    for marker in Path(ckpt_dir).glob("*.diverged"):
        env, condition, seed = re.match(r"([a-z]+)_(.+)_seed(\d+)$", marker.stem).groups()
        runs.add((env, condition, int(seed)))
    return runs


def load_rows(folder: Path, ckpt_dir: Path = HERE / "checkpoints") -> list[dict]:
    """One row per tested critic. Runs that diverged are left out."""
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]
    bad = diverged_runs(ckpt_dir)
    return [r for r in rows if (r["environment"], r["condition"], r["seed"]) not in bad]


def trained(rows: list[dict], env: str) -> list[dict]:
    return [r for r in rows if r["environment"] == env and r["condition"] in TRAINED and not r["push"]]


def new_scores(rows: list[dict], env: str) -> list[float]:
    return [r["score"] for r in rows if r["environment"] == env and r["condition"] == "new" and not r["push"]]


def has_lost_plasticity(score: float, new: list[float], cfg: dict) -> bool:
    """Learns worse than every new critic, with a score at least 1.5 times their median."""
    return score > max(new) and score >= cfg["lost_plasticity"]["median_factor"] * statistics.median(new)


def require_new(rows: list[dict], env: str, cfg: dict) -> list[float]:
    new, needed = new_scores(rows, env), cfg["lost_plasticity"]["n_new_critics"]
    if len(new) < needed:
        raise SystemExit(f"{env}: {len(new)} new critics tested, {needed} needed before others can be compared with them")
    return new


def final_length(rows: list[dict], env: str) -> int | None:
    return max((r["updates"] for r in trained(rows, env)), default=None)


def worst_learners(rows: list[dict], env: str, cfg: dict) -> list[dict]:
    """The worst-scoring critics that lost plasticity, at the final length (at most push.n_worst)."""
    new = require_new(rows, env, cfg)
    final = final_length(rows, env)
    found = [r for r in trained(rows, env) if r["updates"] == final and has_lost_plasticity(r["score"], new, cfg)]
    return sorted(found, key=lambda r: r["score"], reverse=True)[: cfg["push"]["n_worst"]]


def rank_correlation(x: list[float], y: list[float]) -> float:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return math.nan
    return float(spearmanr(x, y).statistic)


def watch_test(rows: list[dict], env: str, cfg: dict) -> dict | None:
    """Does each diagnostic follow the score across the plain critics (seeds x checkpoints)?"""
    final = final_length(rows, env)
    lengths = set(cfg["train"]["checkpoints"][:-1]) | {final}
    chosen = [r for r in trained(rows, env) if r["updates"] in lengths]
    seeds = sorted({r["seed"] for r in chosen})
    if len(seeds) < 3:
        return None  # needs three or more seeds

    results = {}
    for name, (direction, _) in DIAGNOSTICS.items():
        def correlate(group):
            return rank_correlation([r[name] for r in group], [r["score"] for r in group])
        overall = correlate(chosen)
        inside = {f"seed {s}": correlate([r for r in chosen if r["seed"] == s]) for s in seeds}
        passed = (direction * overall >= cfg["watch"]["min_correlation"]
                  and all(direction * value > 0 for value in inside.values()))  # nan compares False
        results[name] = {"correlation": overall, "inside": inside, "passed": passed}
    return {"n_critics": len(chosen), "diagnostics": results}


def push_results(rows: list[dict], env: str, cfg: dict) -> dict:
    """For pushes A to E: what adding and removing the property did, and the verdict."""
    mine = [r for r in rows if r["environment"] == env]
    if not any(r["push"] for r in mine):
        return {}
    new = require_new(rows, env, cfg)
    median = statistics.median(new)
    by_key = {(r["condition"], r["seed"], r["updates"], r["push"]): r for r in mine}

    results = {}
    for letter in "ABCDE":
        out = {"add": {}, "remove": []}
        added = [r for r in mine if r["push"] == f"add_{letter}"]
        out["add"] = {
            "n": len(added),
            "lost": sum(has_lost_plasticity(r["score"], new, cfg) for r in added),
            "carried_out": len(added) == len(cfg["push"]["add_seeds"]) and all(r["carried_out"] for r in added),
        }
        if letter in "DE":  # the control for adding: the same function, the property not changed
            held = [r for r in mine if r["push"] == f"addcontrol_{letter}"]
            out["add"]["control"] = {"n": len(held), "lost": sum(has_lost_plasticity(r["score"], new, cfg) for r in held)}
        for removed in [r for r in mine if r["push"] == f"remove_{letter}"]:
            key = (removed["condition"], removed["seed"], removed["updates"])
            before = by_key[key + ("",)]["score"]
            gap, closed = before - median, before - removed["score"]
            control = None if letter == "C" else before - by_key[key + (f"control_{letter}",)]["score"]
            helped = closed >= cfg["push"]["remove_fraction"] * gap and (control is None or closed > control)
            out["remove"].append({"critic": "_".join(map(str, key)), "gap": gap, "closed": closed,
                                  "control_closed": control, "carried_out": removed["carried_out"], "helped": helped})

        added = out["add"]
        add_ran = added["carried_out"]
        remove_ran = bool(out["remove"]) and all(c["carried_out"] for c in out["remove"])
        add_pass = add_ran and added["lost"] == added["n"]
        if letter in "DE":  # the control must not make all of them lose plasticity too
            held = added["control"]
            add_pass = add_pass and held["n"] == added["n"] and held["lost"] < held["n"]
        remove_pass = remove_ran and all(c["helped"] for c in out["remove"])
        if added["n"] == 0 and not out["remove"]:
            out["verdict"] = "not run"
        elif add_pass or remove_pass:
            out["verdict"] = "pass"
        elif add_ran or remove_ran:
            out["verdict"] = "fail"
        else:
            out["verdict"] = "not carried out"
        results[letter] = out
    return results


def conclude(watch_passed: bool, push: str | None) -> str:
    if push == "not run":
        return "waiting for the push test"
    if push in (None, "not carried out"):
        return "warning sign only" if watch_passed else "no evidence"
    return {
        (True, "pass"): "likely a cause",
        (True, "fail"): "warning sign, or not enough on its own",
        (False, "pass"): "can cause the loss, not shown to be what happened",
        (False, "fail"): "no evidence it is involved",
    }[(watch_passed, push)]


def conclusions(watch: dict, pushes: dict) -> dict:
    out = {}
    for name, (_, letter) in DIAGNOSTICS.items():
        push = None if letter is None else pushes.get(letter, {}).get("verdict", "not run")
        out[name] = conclude(watch["diagnostics"][name]["passed"], push)
    return out


def next_steps(rows: list[dict], env: str, cfg: dict) -> list[str]:
    """What the decision rules fixed in advance say (PLAN.md section 11)."""
    new = require_new(rows, env, cfg)
    final = final_length(rows, env)
    index = {(r["condition"], r["seed"]): r for r in trained(rows, env) if r["updates"] == final}
    lost = {key: has_lost_plasticity(r["score"], new, cfg) for key, r in index.items()}
    lines = [f"final length {final}; new critics: median {statistics.median(new):.3f}, worst {max(new):.3f}",
             "lost plasticity at the final length: "
             + (", ".join(f"{c} seed{s}" for (c, s), v in sorted(lost.items()) if v)
                                            or "none")]
    return lines


def write_csv(rows: list[dict], cfg: dict, path: Path) -> None:
    columns = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    columns.insert(columns.index("score"), "lost_plasticity")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            new = new_scores(rows, row["environment"])
            judged = len(new) >= cfg["lost_plasticity"]["n_new_critics"] and not (row["condition"] == "new" and not row["push"])
            writer.writerow({**row, "lost_plasticity": has_lost_plasticity(row["score"], new, cfg) if judged else ""})


def report(rows: list[dict], cfg: dict) -> str:
    text = ["# v2 results so far", ""]
    final_conclusions = {}
    for env in ENVS:
        if not trained(rows, env) or len(new_scores(rows, env)) < cfg["lost_plasticity"]["n_new_critics"]:
            continue
        text += [f"## {env}", ""] + [f"- {line}" for line in next_steps(rows, env, cfg)] + [""]

        text += ["| condition | seed | updates | score | early | lost plasticity |", "|---|---|---|---|---|---|"]
        new = new_scores(rows, env)
        for r in sorted(trained(rows, env), key=lambda r: (TRAINED.index(r["condition"]), r["seed"], r["updates"])):
            text.append(f"| {r['condition']} | {r['seed']} | {r['updates']} | {r['score']:.3f} | "
                        f"{r['early_score']:.3f} | {'yes' if has_lost_plasticity(r['score'], new, cfg) else 'no'} |")
        text.append("")

        watch = watch_test(rows, env, cfg)
        pushes = push_results(rows, env, cfg)
        if watch:
            text += [f"### Watch test ({watch['n_critics']} plain critics)", "",
                     "| diagnostic | correlation | inside each seed | passes |", "|---|---|---|---|"]
            for name, w in watch["diagnostics"].items():
                inside = ", ".join(f"{c} {v:+.2f}" for c, v in w["inside"].items())
                text.append(f"| {name} | {w['correlation']:+.2f} | {inside} | {'yes' if w['passed'] else 'no'} |")
            text.append("")
        if pushes:
            text += ["### Push tests", "", "| push | added | removals that helped | verdict |",
                     "|---|---|---|---|"]
            for letter, p in pushes.items():
                b = p["add"]
                cell = (f"{b['lost']}/{b['n']} lost plasticity"
                        + (f" (control {b['control']['lost']}/{b['control']['n']})" if "control" in b else "")
                        + ("" if b["carried_out"] else " (not carried out)"))
                helped = sum(c["helped"] and c["carried_out"] for c in p["remove"])
                removals = f"{helped}/{len(p['remove'])}" if p["remove"] else "-"
                text.append(f"| {letter} | {cell} | {removals} | {p['verdict']} |")
            text.append("")
        if watch:
            final_conclusions[env] = conclusions(watch, pushes)

    if final_conclusions:
        envs = list(final_conclusions)
        text += ["## Conclusions", "", "| diagnostic | " + " | ".join(envs) + " | same in both |",
                 "|---|" + "---|" * (len(envs) + 1)]
        for name in DIAGNOSTICS:
            found = [final_conclusions[env][name] for env in envs]
            same = "yes" if len(envs) == 2 and len(set(found)) == 1 else "no" if len(envs) == 2 else "-"
            text.append(f"| {name} | " + " | ".join(found) + f" | {same} |")
        text.append("")
    return "\n".join(text)


SEED_COLOURS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: fixed order, one per seed
PLAIN_TEXT, GREY_TEXT, GRID = "#191919", "#666666", "#efefef"


def write_plots(rows: list[dict], cfg: dict, folder: Path) -> list[Path]:
    """One picture per environment: the score and each diagnostic at every checkpoint, one line per seed.
    The grey band is the range of the new critics; on the score panel the dashed line is the loss line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for env in ENVS:
        mine, new = trained(rows, env), [r for r in rows if r["environment"] == env and r["condition"] == "new" and not r["push"]]
        if not mine or not new:
            continue
        lengths = sorted({r["updates"] for r in mine})
        seeds = sorted({r["seed"] for r in mine})
        panels = [("score", "score (lower is better)", None)] + [
            (name, f"{name} ({'more' if d > 0 else 'less'} expected)", d) for name, (d, _) in DIAGNOSTICS.items()]
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), facecolor="white")
        for ax, (key, title, _) in zip(axes.flat, panels):
            values = [r[key] for r in new]
            ax.axhspan(min(values), max(values), color="#d9d9d9", alpha=0.6, lw=0, label="range of new critics")
            if key == "score":
                loss_line = max(max(values), cfg["lost_plasticity"]["median_factor"] * statistics.median(values))
                ax.axhline(loss_line, color=GREY_TEXT, lw=1, ls="--", label="loss line")
            for seed, colour in zip(seeds, SEED_COLOURS):
                points = sorted((r["updates"], r[key]) for r in mine if r["seed"] == seed)
                ax.plot(*zip(*points), color=colour, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=f"seed {seed}")
            ax.set_xscale("log")
            ax.set_xticks(lengths, [f"{u // 1000}k" for u in lengths])
            ax.minorticks_off()
            ax.set_title(title, fontsize=10, color=PLAIN_TEXT, loc="left")
            ax.grid(axis="y", color=GRID, lw=1)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=GREY_TEXT, labelsize=9)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10)
        fig.supxlabel("updates of training", fontsize=10, color=GREY_TEXT, y=0.08)
        fig.suptitle(f"{env}: plain critics at each checkpoint", fontsize=12, color=PLAIN_TEXT, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.1, 1, 0.97))
        path = folder / f"watch_{env}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    cfg = load_config()
    results = HERE / "results"
    rows = load_rows(results / "tests")
    if not rows:
        raise SystemExit("nothing tested yet")
    write_csv(rows, cfg, results / "tests.csv")
    summary = report(rows, cfg)
    (results / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    for path in write_plots(rows, cfg, results / "plots"):
        print("plot:", path)
    for run in sorted(diverged_runs(HERE / "checkpoints")):
        print("left out, diverged:", *run)


if __name__ == "__main__":
    main()
