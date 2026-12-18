from __future__ import annotations

import csv
import json
import math
import statistics
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data import HERE, load_config

RESULTS = HERE / "results"
SETUPS = ("plain", "scale_held")
EDITS = ("big_features", "big_predictions", "big_output_weights")
VERSIONS = ("new_output_layer", "small_weights", "large_weights")
SETUP_COLOURS = {"plain": "#2a78d6", "scale_held": "#eb6834"}
SEED_COLOURS = ["#257de0", "#f47230", "#00b894"]
GREY = "#d9d9d9"

mean = statistics.fmean


def load_rows(folder):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]


def setup_rows(rows, setup, updates=None, seed=None, kind="trained"):
    return sorted((r for r in rows if r["kind"] == kind and r["setup"] == setup
                   and (updates is None or r["updates"] == updates) and (seed is None or r["seed"] == seed)),
                  key=lambda r: (r["updates"], r["seed"]))


def matched(rows, rho, key="score"):
    """The new critics (seeds 0-9) tested at the same rho."""
    out = [r[key] for r in rows if r["kind"] == "new" and r["rho"] == rho]
    if not out:
        raise SystemExit(f"no baseline tests at rho {rho}")
    return out


def gap(rows, r):
    return r["score"] - statistics.median(matched(rows, r["rho"]))


def lost(rows, r):
    return r["score"] > max(matched(rows, r["rho"]))


def closed_share(rows, critic, changed):
    g = gap(rows, critic)
    # the share of the trained critic's gap to new critics that the change closed
    return (g - gap(rows, changed)) / g if g > 0 else math.nan


def worst_checkpoint(rows, cfg):
    present = [u for u in cfg["train"]["checkpoints"] if setup_rows(rows, "plain", u)]
    return max(present, key=lambda u: mean(r["score"] for r in setup_rows(rows, "plain", u)))


def plain_levels(rows, updates):
    at = setup_rows(rows, "plain", updates)
    return {k: mean(r[k] for r in at) for k in ("feat1", "feat2", "std_q", "norm_out")}


def new_mean(rows, key):
    return mean(r[key] for r in rows if r["kind"] == "new" and r["rho"] == 1.0)


def final_td(cfg, setup):
    """TD loss / rho^2 in the last row of each run's log, averaged over seeds."""
    values = []
    for seed in cfg["train"]["seeds"]:
        path = RESULTS / "train_logs" / f"{setup}_seed{seed}.csv"
        if path.exists():
            with open(path, newline="") as handle:
                last = list(csv.DictReader(handle))[-1]
            if int(last["update"]) == cfg["train"]["updates"]:
                values.append(float(last["td_loss_over_rho2"]))
    return mean(values) if values else math.nan


def manipulation_checks(rows, cfg, points):
    """Checks that scale_held held scale down and still learned its values."""
    rules = cfg["rules"]
    new_feat = new_mean(rows, "feat2")
    failed = []
    for u in points:
        mine, plain = setup_rows(rows, "scale_held", u), setup_rows(rows, "plain", u)
        if not mine or not plain:
            failed.append(f"no critics at {u}")
            continue
        now = {k: mean(r[k] for r in mine) for k in ("mean_abs_q", "feat2")}
        ref_q = mean(r["mean_abs_q"] for r in plain)
        if now["mean_abs_q"] > rules["scale_q_fraction"] * ref_q:
            failed.append(f"|Q| too large at {u}")
        if now["feat2"] > rules["feat_max_ratio"] * new_feat:
            failed.append(f"features too large at {u}")
    td, plain_td = final_td(cfg, "scale_held"), final_td(cfg, "plain")
    if not td <= rules["td_max_ratio"] * plain_td:
        failed.append("TD loss too high at the end")
    return {"carried_out": not failed, "failed": failed}


def training_part(rows, cfg, worst):
    final = cfg["train"]["updates"]
    points = sorted({worst, final})
    check = manipulation_checks(rows, cfg, points)
    closed, complete = {}, True
    for u in points:
        shares = []
        for seed in cfg["train"]["seeds"]:
            plain, held = setup_rows(rows, "plain", u, seed), setup_rows(rows, "scale_held", u, seed)
            if not plain or not held or gap(rows, plain[0]) <= 0:
                complete = False
                continue
            shares.append(closed_share(rows, plain[0], held[0]))
        closed[u] = shares
    prevents = (check["carried_out"] and complete
                and all(s >= cfg["rules"]["prevent_fraction"] for u in points for s in closed[u]))
    necessary = "yes" if prevents else (None if not check["carried_out"] else "no")
    return {"points": points, "check": check, "closed": closed, "prevents": prevents, "necessary": necessary}


def localization(rows, cfg):
    out = {}
    for setup in SETUPS:
        for u in cfg["localize"]["checkpoints"]:
            shares = []
            for changed in setup_rows(rows, setup, u, kind="new_output_layer"):
                base = setup_rows(rows, setup, u, changed["seed"])
                if base:
                    share = closed_share(rows, base[0], changed)
                    if math.isfinite(share):
                        shares.append(share)
            if not shares:
                continue
            share = mean(shares)
            # the new-output-layer copy closing most of the gap places the loss in the output layer, and closing little places it in the hidden layers
            if share >= cfg["localize"]["output_layer_fraction"]:
                where = "output layer"
            elif share < cfg["localize"]["hidden_layer_fraction"]:
                where = "hidden layers"
            else:
                where = "both"
            out[(setup, u)] = {"share": share, "low": min(shares), "high": max(shares), "where": where}
    return out


def weights_or_predictions(rows, cfg):
    """Measures how much of the gap each output-layer version closes for plain training."""
    out = {}
    for u in cfg["localize"]["checkpoints"]:
        trained = setup_rows(rows, "plain", u)
        if not trained:
            continue
        versions = {}
        for kind in VERSIONS:
            shares, failed = [], []
            for changed in setup_rows(rows, "plain", u, kind=kind):
                base = setup_rows(rows, "plain", u, changed["seed"])
                if base and gap(rows, base[0]) > 0:
                    shares.append(closed_share(rows, base[0], changed))
                failed += changed.get("failed", [])
            versions[kind] = {"share": mean(shares) if shares else math.nan, "failed": failed, "n": len(shares)}
        small, large, both = (versions[k] for k in ("small_weights", "large_weights", "new_output_layer"))
        need = cfg["localize"]["output_layer_fraction"]
        if not all(lost(rows, r) for r in trained):
            reading = "no reading: the trained critics have not all lost plasticity"
        elif small["failed"] or large["failed"] or not small["n"] or not large["n"]:
            reading = "no reading: a version was not carried out"
        elif small["share"] >= need and large["share"] >= need:
            reading = "removing either one is enough"
        elif small["share"] >= need:
            reading = "large output weights cause the loss"
        elif large["share"] >= need:
            reading = "the loss is the burden of keeping large predictions"
        elif both["share"] >= need:
            reading = "both have to be removed"
        else:
            reading = "no version brings learning back"
        out[u] = {"versions": versions, "reading": reading}
    return out


def edits_part(rows, cfg, worst):
    plain_gap = mean(gap(rows, r) for r in setup_rows(rows, "plain", worst))
    out = {}
    for name in EDITS:
        mine = [r for r in rows if r["kind"] == "edit" and r["edit"] == name]
        carried = len(mine) == len(cfg["baseline"]["heldout_seeds"]) and all(r["carried_out"] for r in mine)
        passes = [lost(rows, r) and gap(rows, r) >= cfg["rules"]["suff_fraction"] * plain_gap for r in mine]
        out[name] = {"carried_out": carried, "sufficient": all(passes) if carried else None,
                     "passed": sum(passes), "critics": mine, "plain_gap": plain_gap}
    return out


TRACKED = {"log_feat2": +1, "log_absQ": +1}


def table_of(rows):
    frame = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows])
    frame["log_feat2"] = np.log(frame["feat2"])
    frame["log_absQ"] = np.log(frame["mean_abs_q"])
    frame["log_step"] = np.log1p(frame["updates"])
    frame["new_output_layer"] = (frame["kind"] == "new_output_layer").astype(float)
    frame["group"] = np.where(frame["kind"] == "unedited", "new", frame["setup"])
    return frame


def within_trajectory(frame, cfg):
    out = {setup: {k: [] for k in TRACKED} for setup in SETUPS}
    for setup in SETUPS:
        rho = cfg["setups"][setup]["rho"]
        for seed in cfg["train"]["seeds"]:
            start = frame[(frame.kind == "new") & (frame.seed == seed) & (frame.rho == rho)]
            run = frame[(frame.kind == "trained") & (frame.setup == setup) & (frame.seed == seed)].sort_values("updates")
            # one seed's path is the new critic, then each checkpoint in order, and correlations are taken within each path
            points = pd.concat([start, run])
            points = points[np.isfinite(points.score)]
            for key in TRACKED:
                if len(points) >= 3 and points[key].nunique() > 1 and points["score"].nunique() > 1:
                    out[setup][key].append(spearmanr(points[key], points["score"]).correlation)
    return {setup: {k: (mean(v) if v else math.nan) for k, v in cells.items()} for setup, cells in out.items()}


def mixed_model(frame):
    import statsmodels.formula.api as smf

    predictors = ["log_feat2", "log_absQ", "log_step"]
    frame = frame[~frame.kind.isin(["small_weights", "large_weights"])]  # hand-made copies, not tracked
    data = frame[np.isfinite(frame[predictors + ["score"]]).all(axis=1)].copy()
    for p in predictors:
        data[p] = (data[p] - data[p].mean()) / data[p].std()
    formula = "score ~ " + " + ".join(predictors) + " + C(group, Treatment('new')) + new_output_layer"
    out = {"n": len(data), "dropped": len(frame) - len(data)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # seed is the group, so critics from one seed are not treated as independent
            fit = smf.mixedlm(formula, data, groups=data["seed"]).fit()
            limits = fit.conf_int()
            out["coefficients"] = {p: (float(fit.params[p]), float(limits.loc[p, 0]), float(limits.loc[p, 1]))
                                   for p in predictors}
        except Exception as error:
            out["error"] = f"the mixed model could not be fitted: {error}"
        try:  # predict the edits from a model fitted without them
            rest = data[data.kind != "edit"]
            edits = data[data.kind == "edit"].copy()
            fit = smf.mixedlm(formula, rest, groups=rest["seed"]).fit()
            edits["group"] = "new"
            out["edits"] = list(zip(edits["id"], fit.predict(edits).tolist(), edits["score"].tolist()))
        except Exception as error:
            out["edits_error"] = f"the edits could not be predicted: {error}"
    return out


def tracking_part(rows, cfg):
    frame = table_of(rows)
    tracked = within_trajectory(frame, cfg)
    model = mixed_model(frame)
    rules = cfg["rules"]
    related = {}
    for key in ("log_feat2", "log_absQ"):
        sign = TRACKED[key]
        values = [tracked[setup][key] for setup in SETUPS]
        enough = sum(sign * v >= rules["related_min_corr"] for v in values) >= rules["related_min_setups"]
        opposite = any(sign * v <= -rules["related_min_corr"] for v in values)
        coefficient = model.get("coefficients", {}).get(key)
        confirmed = bool(coefficient) and (coefficient[1] > 0 if sign > 0 else coefficient[2] < 0)
        related[key] = enough and not opposite and confirmed
    return {"tracked": tracked, "model": model, "related": related, "frame": frame}


def verdict(necessary, sufficient, related):
    if necessary is None or sufficient is None:
        return "no verdict: a needed part was not carried out"
    yes = necessary == "yes"
    if sufficient and related:
        return "a cause" if yes else "can cause the loss; other routes exist here"
    if not sufficient and related:
        return "a contributor that needs another factor" if yes else "a marker of plasticity, not a cause"
    if not sufficient and not related and not yes:
        return "not involved"
    return "the plan's table has no row for this combination"


def any_sufficient(*values):
    """Sufficient if any edit passes; unknown if none passes and some were not carried out."""
    if any(v is True for v in values):
        return True
    return None if any(v is None for v in values) else False


def conclusions(a, b, c):
    s = {name: b[name]["sufficient"] for name in EDITS}
    r = c["related"]
    lines = [("scale (any form)", any_sufficient(*s.values()), r["log_feat2"] or r["log_absQ"]),
             ("scale: hidden features", s["big_features"], r["log_feat2"]),
             ("scale: output", any_sufficient(s["big_predictions"], s["big_output_weights"]), r["log_absQ"])]
    n = a["necessary"]
    return [(name, n, suff, rel, verdict(n, suff, rel)) for name, suff, rel in lines]


def replace_pattern_reading(rows, worst):
    plain = setup_rows(rows, "plain", worst)
    top = max(matched(rows, 1.0, "replace_auc"))
    gone = [r for r in plain if lost(rows, r)]
    if not gone:
        reading = "no plain critic lost plasticity"
    elif all(r["replace_auc"] <= top for r in gone):
        reading = "worse on add_and_keep only"
    elif all(r["replace_auc"] > top for r in gone):
        reading = "worse on both"
    else:
        reading = "mixed"
    return {"reading": reading, "plain_replace_auc": [r["replace_auc"] for r in gone], "new_largest_replace_auc": top}


def json_safe(x):
    """Turns a result into plain JSON values: string keys, numbers, no NaN."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [json_safe(v) for v in x]
    if x is None or isinstance(x, (bool, str)):
        return x
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return x


def collect_results(rows, cfg, worst, a, loc, split, b, c):
    model = c["model"]
    return {
        "env": cfg["env"],
        "new_critics": {f"{rho:g}": {"median": statistics.median(matched(rows, rho)), "worst": max(matched(rows, rho))}
                        for rho in cfg["test"]["rhos"]},
        "worst_checkpoint": worst,
        "conclusions": [{"property": name, "necessary": n, "sufficient": suff, "related": rel, "conclusion": text}
                        for name, n, suff, rel, text in conclusions(a, b, c)],
        "where_the_loss_sits": [{"setup": s, "updates": u, **x} for (s, u), x in loc.items()],
        "weights_or_old_predictions": [{"updates": u, **x} for u, x in split.items()],
        "replace_pattern": replace_pattern_reading(rows, worst),
        "training": {"updates_checked": a["points"], "scale_held_carried_out": a["check"]["carried_out"],
                     "failed": a["check"]["failed"],
                     "closed_share_per_seed": a["closed"], "prevents_the_loss": a["prevents"]},
        "scores": {u: {s: mean(r["score"] for r in setup_rows(rows, s, u)) if setup_rows(rows, s, u) else None
                       for s in SETUPS} for u in cfg["train"]["checkpoints"]},
        "edits": {"plain_gap": b[EDITS[0]]["plain_gap"],
                  **{name: {"carried_out": x["carried_out"], "sufficient": x["sufficient"], "passed": x["passed"],
                            "critics": [{k: r[k] for k in ("seed", "score", "factors", "failed")} for r in x["critics"]]}
                     for name, x in b.items()}},
        "tracking": {
            "correlations": c["tracked"],
            "related": c["related"],
            "mixed_model": {
                "n": model["n"], "dropped": model["dropped"],
                "coefficients": {p: {"coefficient": v[0], "low": v[1], "high": v[2]}
                                 for p, v in model.get("coefficients", {}).items()},
                **{k: model[k] for k in ("error", "edits_error") if k in model},
                "edits_predicted": [{"critic": i, "predicted": p, "actual": y} for i, p, y in model.get("edits", [])]}},
    }


def plots(rows, cfg, worst, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = RESULTS / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#efefef"})

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def band(ax, values, label=None, axis="y"):
        values = [v for v in values if math.isfinite(v)]
        span = ax.axhspan if axis == "y" else ax.axvspan
        span(min(values), max(values), color=GREY, alpha=0.6, lw=0, label=label)

    measures = [("score", "score (higher is worse)", True), ("feat2", "feature size h2", True),
                ("mean_abs_q", "mean |Q|", True)]
    fig, axes = plt.subplots(len(SETUPS), len(measures), figsize=(10, 5.5), squeeze=False)
    for i, setup in enumerate(SETUPS):
        rho = cfg["setups"][setup]["rho"]
        for j, (key, title, log) in enumerate(measures):
            ax = axes[i][j]
            band(ax, matched(rows, rho, key), "new critics")
            for n, seed in enumerate(cfg["train"]["seeds"]):
                start = [r for r in rows if r["kind"] == "new" and r["seed"] == seed and r["rho"] == rho]
                line = start + setup_rows(rows, setup, seed=seed)
                ax.plot([r["updates"] for r in line], [r[key] for r in line], marker="o", ms=3,
                        color=SEED_COLOURS[n], label=f"seed {seed}")
            ax.set_xscale("symlog", linthresh=500)
            if log:
                ax.set_yscale("log")
            ax.set_title(f"{setup}: {title}")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "trajectories")

    final = cfg["train"]["updates"]
    points = sorted({worst, final})
    fig, axes = plt.subplots(1, len(points), figsize=(5 * len(points), 4), sharey=True, squeeze=False)
    for ax, u in zip(axes[0], points):
        for i, setup in enumerate(SETUPS):
            values = [r["score"] for r in setup_rows(rows, setup, u)]
            ax.scatter([i] * len(values), values, color=SETUP_COLOURS[setup], s=30)
            if values:
                ax.hlines(mean(values), i - 0.25, i + 0.25, color=SETUP_COLOURS[setup])
        ax.set_xticks(range(len(SETUPS)), SETUPS)
        ax.set_title(f"score at {u} updates")
        band(ax, matched(rows, 1.0), "new critics, rho 1")
    axes[0][0].legend()
    save(fig, "training")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(EDITS):
        for n, seed in enumerate(cfg["baseline"]["heldout_seeds"]):
            plain = [r for r in rows if r["kind"] == "unedited" and r["seed"] == seed]
            edited = [r for r in rows if r["kind"] == "edit" and r["edit"] == name and r["seed"] == seed]
            if plain and edited:
                x = i + (n - 1) * 0.2
                ax.plot([x, x], [plain[0]["score"], edited[0]["score"]], color="#999999", lw=1)
                ax.scatter([x], [plain[0]["score"]], color="white", edgecolor=SEED_COLOURS[n], zorder=3)
                ax.scatter([x], [edited[0]["score"]], color=SEED_COLOURS[n], zorder=3,
                           label=f"seed {seed}" if i == 0 else None)
    ax.axhline(mean(r["score"] for r in setup_rows(rows, "plain", worst)), ls="--", color="#666666",
               label="plain training at its worst")
    ax.set_xticks(range(len(EDITS)), EDITS)
    ax.set_ylabel("score (open = unedited, filled = edited)")
    ax.legend()
    save(fig, "edits")

    frame = c["frame"]
    keys = [("log_feat2", "log feature size h2"), ("log_absQ", "log mean |Q|")]
    fig, axes = plt.subplots(1, len(keys), figsize=(8, 3.6), squeeze=False)
    for ax, (key, title) in zip(axes[0], keys):
        for group, colour in [("new", "#999999"), *SETUP_COLOURS.items()]:
            part = frame[(frame.group == group) & ~frame.kind.isin(VERSIONS)]
            ax.scatter(part[key], part.score, s=14, color=colour, label=group)
        part = frame[frame.kind == "edit"]
        ax.scatter(part[key], part.score, s=28, marker="x", color="#191919", label="edits")
        ax.set_xlabel(title)
        ax.set_yscale("log")
    axes[0][0].set_ylabel("score")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "tracking")

    checkpoints = cfg["localize"]["checkpoints"]
    fig, axes = plt.subplots(1, len(SETUPS), figsize=(7, 3.6), sharey=True, squeeze=False)
    for ax, setup in zip(axes[0], SETUPS):
        band(ax, matched(rows, cfg["setups"][setup]["rho"]), "new critics")
        for i, u in enumerate(checkpoints):
            for offset, kind, marker, label in ((-0.24, "trained", "o", "as trained"),
                                                (-0.08, "new_output_layer", "s", "new output layer"),
                                                (0.08, "small_weights", "v", "small weights"),
                                                (0.24, "large_weights", "^", "large weights")):
                values = [r["score"] for r in setup_rows(rows, setup, u, kind=kind)]
                ax.scatter([i + offset] * len(values), values, marker=marker, edgecolor=SETUP_COLOURS[setup],
                           facecolor=SETUP_COLOURS[setup] if kind == "trained" else "white",
                           label=label if i == 0 else None)
        ax.set_xticks(range(len(checkpoints)), [str(u) for u in checkpoints])
        ax.set_title(setup)
    axes[0][0].set_ylabel("score")
    axes[0][0].legend(fontsize=7)
    save(fig, "new_output_layer")

    fig, axes = plt.subplots(1, len(SETUPS), figsize=(8, 3.8), sharey=True, squeeze=False)
    for ax, setup in zip(axes[0], SETUPS):
        rho = cfg["setups"][setup]["rho"]
        band(ax, matched(rows, rho, "replace_auc"), "new critics", "y")
        band(ax, matched(rows, rho), None, "x")
        for u in cfg["train"]["checkpoints"]:
            mine = setup_rows(rows, setup, u)
            if not mine:
                continue
            x, y = mean(r["score"] for r in mine), mean(r["replace_auc"] for r in mine)
            ax.scatter([x], [y], color=SETUP_COLOURS[setup])
            ax.annotate(f"{u // 1000}k" if u >= 1000 else str(u), (x, y), fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(setup)
        ax.set_xlabel("score (add_and_keep final error)")
    axes[0][0].set_ylabel("replace_pattern AUC")
    axes[0][0].legend(fontsize=7)
    save(fig, "replace_pattern")


def main():
    cfg = load_config()
    rows = load_rows(RESULTS / "tests")
    worst = worst_checkpoint(rows, cfg)
    a = training_part(rows, cfg, worst)
    loc = localization(rows, cfg)
    split = weights_or_predictions(rows, cfg)
    b = edits_part(rows, cfg, worst)
    c = tracking_part(rows, cfg)
    c["frame"].drop(columns=["group"]).to_csv(RESULTS / "tests.csv", index=False)
    out = json_safe(collect_results(rows, cfg, worst, a, loc, split, b, c))
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plots(rows, cfg, worst, c)


if __name__ == "__main__":
    main()
