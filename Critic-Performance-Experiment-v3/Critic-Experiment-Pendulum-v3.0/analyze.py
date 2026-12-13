"""Parts A, B and C, the conclusions, the plots and summary.md (PLAN.md sections 8-11, 14).

    python analyze.py
"""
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
ARMS = ("A1", "A2", "A3", "A4")
EDITS = ("B1", "B2", "B3", "B4")
ARM_COLOURS = {"A1": "#2a78d6", "A2": "#eb6834", "A3": "#1baf7a", "A4": "#eda100"}
SEED_COLOURS = ["#257de0", "#f47230", "#00b894"]
GREY = "#d9d9d9"

mean = statistics.fmean


def load_rows(folder) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]


def arm_rows(rows, arm, updates=None, seed=None, kind="arm") -> list[dict]:
    return sorted((r for r in rows if r["kind"] == kind and r["arm"] == arm
                   and (updates is None or r["updates"] == updates) and (seed is None or r["seed"] == seed)),
                  key=lambda r: (r["updates"], r["seed"]))


def matched(rows, rho, key="score") -> list[float]:
    """The new critics (seeds 0-9) tested at the same rho."""
    out = [r[key] for r in rows if r["kind"] == "new" and r["rho"] == rho]
    if not out:
        raise SystemExit(f"no baseline tests at rho {rho}")
    return out


def gap(rows, r) -> float:
    return r["score"] - statistics.median(matched(rows, r["rho"]))


def lost(rows, r) -> bool:
    return r["score"] > max(matched(rows, r["rho"]))


def closed_share(rows, critic, changed) -> float:
    g = gap(rows, critic)
    return (g - gap(rows, changed)) / g if g > 0 else math.nan


def worst_checkpoint(rows, cfg) -> int:
    present = [u for u in cfg["train"]["checkpoints"] if arm_rows(rows, "A1", u)]
    return max(present, key=lambda u: mean(r["score"] for r in arm_rows(rows, "A1", u)))


def a1_levels(rows, cfg, updates) -> dict:
    at = arm_rows(rows, "A1", updates)
    return {k: mean(r[k] for r in at) for k in ("feat1", "feat2", "std_q", "srank2", "norm_out")}


def new_mean(rows, key) -> float:
    return mean(r[key] for r in rows if r["kind"] == "new" and r["rho"] == 1.0)


def final_td(cfg, arm) -> float:
    """TD loss / rho^2 in the last row of each run's log, averaged over seeds."""
    values = []
    for seed in cfg["train"]["seeds"]:
        path = RESULTS / "train_logs" / f"{arm}_seed{seed}.csv"
        if path.exists():
            with open(path, newline="") as handle:
                last = list(csv.DictReader(handle))[-1]
            if int(last["update"]) == cfg["train"]["updates"]:
                values.append(float(last["td_loss_over_rho2"]))
    return mean(values) if values else math.nan


# ---- Part A ----

def manipulation_checks(rows, cfg, points) -> dict:
    rules = cfg["rules"]
    low, high = rules["off_target_band"]
    new_feat, new_srank = new_mean(rows, "feat2"), new_mean(rows, "srank2")
    out = {}
    for arm in ("A2", "A3", "A4"):
        on_failed, off_failed, numbers = [], [], []
        for u in points:
            mine, plain = arm_rows(rows, arm, u), arm_rows(rows, "A1", u)
            if not mine or not plain:
                on_failed.append(f"no critics at {u}")
                continue
            now = {k: mean(r[k] for r in mine) for k in ("mean_abs_q", "feat2", "srank2")}
            ref = {k: mean(r[k] for r in plain) for k in ("mean_abs_q", "feat2", "srank2")}
            numbers.append(f"at {u}: |Q| {now['mean_abs_q']:.3g} (A1 {ref['mean_abs_q']:.3g}), "
                           f"h2 {now['feat2']:.3g} (A1 {ref['feat2']:.3g}, new {new_feat:.3g}), "
                           f"SRank {now['srank2']:.0f} (A1 {ref['srank2']:.0f}, new {new_srank:.0f})")
            if arm in ("A2", "A4"):
                if now["mean_abs_q"] > rules["scale_q_fraction"] * ref["mean_abs_q"]:
                    on_failed.append(f"|Q| too large at {u}")
                if now["feat2"] > rules["feat_max_ratio"] * new_feat:
                    on_failed.append(f"features too large at {u}")
            if arm in ("A3", "A4") and now["srank2"] < rules["srank_min_fraction"] * new_srank:
                on_failed.append(f"SRank too low at {u}")
            if arm == "A2" and not low <= now["srank2"] / ref["srank2"] <= high:
                off_failed.append(f"SRank moved at {u}")
            if arm == "A3":
                for key in ("mean_abs_q", "feat2"):
                    if not low <= now[key] / ref[key] <= high:
                        off_failed.append(f"{key} moved at {u}")
        td, plain_td = final_td(cfg, arm), final_td(cfg, "A1")
        numbers.append(f"TD loss/rho^2 at the end: {td:.3g} (A1 {plain_td:.3g})")
        if not td <= rules["td_max_ratio"] * plain_td:
            on_failed.append("TD loss too high at the end")
        out[arm] = {"carried_out": not on_failed, "confounded": bool(off_failed),
                    "failed": on_failed, "off_target": off_failed, "numbers": numbers}
    return out


def part_a(rows, cfg, worst) -> dict:
    final = cfg["train"]["updates"]
    points = sorted({worst, final})
    seeds = cfg["train"]["seeds"]
    checks = manipulation_checks(rows, cfg, points)
    closed, prevents = {}, {}
    for arm in ("A2", "A3", "A4"):
        closed[arm] = {}
        complete = True
        for u in points:
            shares = []
            for seed in seeds:
                a1, mine = arm_rows(rows, "A1", u, seed), arm_rows(rows, arm, u, seed)
                if not a1 or not mine or gap(rows, a1[0]) <= 0:
                    complete = False
                    continue
                shares.append((gap(rows, a1[0]) - gap(rows, mine[0])) / gap(rows, a1[0]))
            closed[arm][u] = shares
        prevents[arm] = (checks[arm]["carried_out"] and complete
                         and all(s >= cfg["rules"]["prevent_fraction"] for u in points for s in closed[arm][u]))

    effects = {}
    for u in points:
        per_seed = {"scale": [], "rank": [], "interaction": []}
        for seed in seeds:
            found = [arm_rows(rows, arm, u, seed) for arm in ARMS]
            if not all(found):
                continue
            g1, g2, g3, g4 = (gap(rows, f[0]) for f in found)
            if g1 <= 0:
                continue
            per_seed["scale"].append(((g1 - g2) + (g3 - g4)) / 2 / g1)
            per_seed["rank"].append(((g1 - g3) + (g2 - g4)) / 2 / g1)
            per_seed["interaction"].append(((g1 - g2) - (g3 - g4)) / g1)
        effects[u] = per_seed

    necessity = {}
    for name, single in (("scale", "A2"), ("rank", "A3")):
        if prevents[single]:
            necessity[name] = "yes"
        elif not checks[single]["carried_out"]:
            necessity[name] = None
        elif prevents["A4"] and not prevents["A2"] and not prevents["A3"]:
            necessity[name] = "jointly"
        else:
            necessity[name] = "no"
    return {"points": points, "checks": checks, "closed": closed, "prevents": prevents,
            "effects": effects, "necessity": necessity}


def localization(rows, cfg) -> dict:
    out = {}
    for arm in ARMS:
        for u in cfg["localize"]["checkpoints"]:
            shares = []
            for reset in arm_rows(rows, arm, u, kind="reset"):
                base = arm_rows(rows, arm, u, reset["seed"])
                if base:
                    share = closed_share(rows, base[0], reset)
                    if math.isfinite(share):
                        shares.append(share)
            if not shares:
                continue
            share = mean(shares)
            if share >= cfg["localize"]["output_layer_fraction"]:
                where = "output layer"
            elif share < cfg["localize"]["hidden_layer_fraction"]:
                where = "hidden layers"
            else:
                where = "both"
            out[(arm, u)] = {"share": share, "low": min(shares), "high": max(shares), "where": where}
    return out


def timing(rows, cfg) -> list[dict]:
    """For A1: the first checkpoint at which each thing happens."""
    new_srank, new_feat = new_mean(rows, "srank2"), new_mean(rows, "feat2")
    tests = {"lost": lambda r: lost(rows, r),
             "srank_fell": lambda r: r["srank2"] < cfg["rules"]["srank_min_fraction"] * new_srank,
             "features_grew": lambda r: r["feat2"] > cfg["rules"]["feat_max_ratio"] * new_feat}
    out = []
    for seed in cfg["train"]["seeds"]:
        line = {"seed": seed}
        for name, test in tests.items():
            line[name] = next((r["updates"] for r in arm_rows(rows, "A1", seed=seed) if test(r)), None)
        out.append(line)
    return out


# ---- Part B ----

def part_b(rows, cfg, worst) -> dict:
    a1 = arm_rows(rows, "A1", worst)
    a1_gap = mean(gap(rows, r) for r in a1)
    out = {}
    for name in EDITS:
        mine = [r for r in rows if r["kind"] == "edit" and r["edit"] == name]
        carried = len(mine) == len(cfg["baseline"]["heldout_seeds"]) and all(r["carried_out"] for r in mine)
        passes = [lost(rows, r) and gap(rows, r) >= cfg["rules"]["suff_fraction"] * a1_gap for r in mine]
        out[name] = {"carried_out": carried, "sufficient": all(passes) if carried else None,
                     "passed": sum(passes), "critics": mine, "a1_gap": a1_gap}
    return out


# ---- Part C ----

TRACKED = {"log_feat2": +1, "log_absQ": +1, "srank2": -1, "log_elr": None, "ntk_erank": None}


def table_of(rows) -> pd.DataFrame:
    frame = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows])
    frame["log_feat2"] = np.log(frame["feat2"])
    frame["log_absQ"] = np.log(frame["mean_abs_q"])
    frame["log_elr"] = np.log(frame["elr"])
    frame["log_step"] = np.log1p(frame["updates"])
    frame["reset"] = (frame["kind"] == "reset").astype(float)
    frame["group"] = np.where(frame["kind"] == "heldout", "new", frame["arm"])
    return frame


def within_trajectory(frame, cfg) -> dict:
    out = {arm: {k: [] for k in TRACKED} for arm in ARMS}
    for arm in ARMS:
        rho = cfg["arms"][arm]["rho"]
        for seed in cfg["train"]["seeds"]:
            start = frame[(frame.kind == "new") & (frame.seed == seed) & (frame.rho == rho)]
            run = frame[(frame.kind == "arm") & (frame.arm == arm) & (frame.seed == seed)].sort_values("updates")
            points = pd.concat([start, run])
            points = points[np.isfinite(points.score)]
            for key in TRACKED:
                if len(points) >= 3 and points[key].nunique() > 1 and points["score"].nunique() > 1:
                    out[arm][key].append(spearmanr(points[key], points["score"]).correlation)
    return {arm: {k: (mean(v) if v else math.nan) for k, v in cells.items()} for arm, cells in out.items()}


def mixed_model(frame) -> dict:
    import statsmodels.formula.api as smf

    predictors = ["log_feat2", "log_absQ", "srank2", "log_elr", "log_step"]
    data = frame[np.isfinite(frame[predictors + ["score"]]).all(axis=1)].copy()
    for p in predictors:
        data[p] = (data[p] - data[p].mean()) / data[p].std()
    formula = "score ~ " + " + ".join(predictors) + " + C(group, Treatment('new')) + reset"
    out = {"n": len(data), "dropped": len(frame) - len(data)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm(formula, data, groups=data["seed"]).fit()
            limits = fit.conf_int()
            out["coefficients"] = {p: (float(fit.params[p]), float(limits.loc[p, 0]), float(limits.loc[p, 1]))
                                   for p in predictors}
        except Exception as error:
            out["error"] = f"the mixed model could not be fitted: {error}"
        try:  # section 10.3: predict the edits from a model fitted without them
            rest = data[data.kind != "edit"]
            edits = data[data.kind == "edit"].copy()
            fit = smf.mixedlm(formula, rest, groups=rest["seed"]).fit()
            edits["group"] = "new"
            out["edits"] = list(zip(edits["id"], fit.predict(edits).tolist(), edits["score"].tolist()))
        except Exception as error:
            out["edits_error"] = f"the edits could not be predicted: {error}"
        try:  # possible link: NTK summaries against scale and rank
            for p in ("ntk_trace", "ntk_max", "ntk_erank"):
                data[p] = np.log(data[p])
                data[p] = (data[p] - data[p].mean()) / data[p].std()
            out["aic"] = {
                name: float(smf.mixedlm("score ~ " + terms, data, groups=data["seed"]).fit(reml=False).aic)
                for name, terms in (("NTK", "ntk_trace + ntk_max + ntk_erank"),
                                    ("scale and rank", "log_feat2 + log_absQ + srank2"))}
        except Exception as error:
            out["aic_error"] = f"the NTK comparison failed: {error}"
    return out


def part_c(rows, cfg) -> dict:
    frame = table_of(rows)
    tracked = within_trajectory(frame, cfg)
    model = mixed_model(frame)
    rules = cfg["rules"]
    related = {}
    for key in ("log_feat2", "log_absQ", "srank2"):
        sign = TRACKED[key]
        values = [tracked[arm][key] for arm in ARMS]
        enough = sum(sign * v >= rules["related_min_corr"] for v in values) >= rules["related_min_arms"]
        opposite = any(sign * v <= -rules["related_min_corr"] for v in values)
        coefficient = model.get("coefficients", {}).get(key)
        confirmed = bool(coefficient) and (coefficient[1] > 0 if sign > 0 else coefficient[2] < 0)
        related[key] = enough and not opposite and confirmed
    return {"tracked": tracked, "model": model, "related": related, "frame": frame}


# ---- conclusions ----

def verdict(necessary, sufficient, related) -> str:
    if necessary is None or sufficient is None:
        return "no verdict: a needed part was not carried out"
    yes = necessary in ("yes", "jointly")
    if sufficient and related:
        return {"yes": "a cause", "jointly": "a cause together with the other property",
                "no": "can cause the loss; other routes exist here"}[necessary]
    if not sufficient and related:
        return "a contributor that needs another factor" if yes else "a marker of plasticity, not a cause"
    if not sufficient and not related and not yes:
        return "not involved"
    return "the plan's table has no row for this combination"


def either(*values):
    """Sufficient if any edit passes; unknown if none passes and some were not carried out."""
    if any(v is True for v in values):
        return True
    return None if any(v is None for v in values) else False


def conclusions(a, b, c) -> list[tuple]:
    s = {name: b[name]["sufficient"] for name in EDITS}
    r = c["related"]
    lines = [("scale (any form)", a["necessity"]["scale"], either(s["B1"], s["B2"], s["B4"]),
              r["log_feat2"] or r["log_absQ"]),
             ("scale: hidden features", a["necessity"]["scale"], s["B1"], r["log_feat2"]),
             ("scale: output", a["necessity"]["scale"], either(s["B2"], s["B4"]), r["log_absQ"]),
             ("rank", a["necessity"]["rank"], s["B3"], r["srank2"])]
    return [(name, n, suff, rel, verdict(n, suff, rel)) for name, n, suff, rel in lines]


def keeping_reading(rows, worst) -> str:
    a1 = arm_rows(rows, "A1", worst)
    top = max(matched(rows, 1.0, "t4_auc"))
    gone = [r for r in a1 if lost(rows, r)]
    if not gone:
        return f"No A1 critic has lost plasticity at {worst}, so there is nothing to read from T4."
    values = ", ".join(f"{r['t4_auc']:.3g}" for r in gone)
    head = f"A1 at {worst}: T4 AUC {values}; new critics' largest {top:.3g}. "
    if all(r["t4_auc"] <= top for r in gone):
        return head + ("Lost plasticity on the score (T2) but not on T4: part of the measured loss is the burden of keeping "
                       "the current predictions, not a lost ability to learn.")
    if all(r["t4_auc"] > top for r in gone):
        return head + "Worse on T4 too: the loss is a general loss of the ability to learn."
    return head + "Mixed: T4 is worse in some seeds and not in others."


# ---- report ----

def fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.3f}" if abs(x) < 1000 else f"{x:.3g}"
    return str(x)


def table(header: list[str], lines: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(fmt(v) for v in line) + " |" for line in lines), ""]


def summary(rows, cfg, worst, a, loc, when, b, c) -> str:
    text = [f"# v3 results: {cfg['env']}", ""]
    for rho in cfg["test"]["rhos"]:
        new = matched(rows, rho)
        text.append(f"- new critics at rho {rho:g}: median {statistics.median(new):.3f}, worst {max(new):.3f}")
    text += [f"- A1's worst checkpoint: {worst}", "", "## Conclusions", ""]

    for u in cfg["localize"]["checkpoints"]:
        if ("A1", u) in loc:
            x = loc[("A1", u)]
            text.append(f"- A1 at {u}: a new output layer closes {x['share']:.0%} of the gap "
                        f"(range {x['low']:.0%} to {x['high']:.0%}): the loss sits in "
                        + ("both the output layer and the hidden layers." if x["where"] == "both"
                           else f"the {x['where']}."))
            if x["where"] == "output layer":
                text.append("  - So rank collapse and hidden-layer scale cannot be its main cause, "
                            "whatever Parts A-C say.")
            if x["where"] == "hidden layers":
                text.append("  - So the output-layer parts of scale (B2, B4) cannot be its main cause.")
    text += [f"- {keeping_reading(rows, worst)}", ""]
    text += table(["property", "necessary (A)", "sufficient (B)", "related (C)", "conclusion"],
                  [list(line) for line in conclusions(a, b, c)])

    text += ["## Part A: necessity", ""]
    for arm, check in a["checks"].items():
        state = "carried out" if check["carried_out"] else "NOT CARRIED OUT: " + "; ".join(check["failed"])
        if check["confounded"]:
            state += "; CONFOUNDED: " + "; ".join(check["off_target"])
        text += [f"- **{arm}**: {state}", *(f"  - {n}" for n in check["numbers"])]
    text += ["", "Share of A1's gap each arm closes (per seed):", ""]
    text += table(["arm", *(f"at {u}" for u in a["points"]), "prevents the loss"],
                  [[arm, *(", ".join(f"{s:.0%}" for s in a["closed"][arm][u]) or "-" for u in a["points"]),
                    a["prevents"][arm]] for arm in ("A2", "A3", "A4")])
    text += ["Effects, as a share of A1's gap (mean, range over seeds):", ""]
    text += table(["checkpoint", "scale", "rank", "interaction"],
                  [[u, *(f"{mean(v):.0%} ({min(v):.0%} to {max(v):.0%})" if v else "-"
                         for v in a["effects"][u].values())] for u in a["points"]])

    text += ["## Scores per arm (mean over seeds)", ""]
    text += table(["updates", *ARMS],
                  [[u, *(mean(r["score"] for r in arm_rows(rows, arm, u)) if arm_rows(rows, arm, u) else None
                         for arm in ARMS)] for u in cfg["train"]["checkpoints"]])

    text += ["## Where the loss sits (output-layer reset)", ""]
    text += table(["arm", "updates", "share of the gap closed", "range", "where"],
                  [[arm, u, f"{x['share']:.0%}", f"{x['low']:.0%} to {x['high']:.0%}", x["where"]]
                   for (arm, u), x in loc.items()])

    text += ["## Timing (A1, first checkpoint at which it happens)", ""]
    text += table(["seed", "lost plasticity", "SRank fell", "features grew"],
                  [[t["seed"], t["lost"], t["srank_fell"], t["features_grew"]] for t in when])

    text += ["## Part B: sufficiency", "",
             f"A1's gap at its worst checkpoint: {b['B1']['a1_gap']:.3f}", ""]
    for name, x in b.items():
        text.append(f"- **{name}**: " + ("NOT CARRIED OUT" if not x["carried_out"] else
                    f"sufficient: {fmt(x['sufficient'])} ({x['passed']} of {len(x['critics'])} critics)"))
        for r in x["critics"]:
            line = f"  - seed {r['seed']}: score {r['score']:.3f}, factors " \
                   + ", ".join(f"{k} {v:.3g}" for k, v in r["factors"].items())
            if r["failed"]:
                line += "; failed checks: " + "; ".join(r["failed"])
            text.append(line)
    text += ["", "## Part C: relatedness", "", "Correlation of score with each property along training "
             "(mean over seeds):", ""]
    text += table(["arm", *TRACKED], [[arm, *(c["tracked"][arm][k] for k in TRACKED)] for arm in ARMS])
    model = c["model"]
    if "coefficients" in model:
        text += [f"Mixed model ({model['n']} critics, {model['dropped']} left out):", ""]
        text += table(["predictor", "coefficient", "95% low", "95% high"],
                      [[p, *v] for p, v in model["coefficients"].items()])
    for key in ("error", "edits_error", "aic_error"):
        if key in model:
            text += [f"- {model[key]}", ""]
    text += ["Related: " + ", ".join(f"{k} {fmt(v)}" for k, v in c["related"].items()), ""]
    if "edits" in model:
        text += ["Edited critics, predicted by the model fitted without them:", ""]
        text += table(["critic", "predicted", "actual"], [list(x) for x in model["edits"]])
    if "aic" in model:
        text += ["AIC (lower fits better): " + ", ".join(f"{k} {v:.1f}" for k, v in model["aic"].items()), ""]
    return "\n".join(text)


# ---- plots ----

def plots(rows, cfg, worst, c) -> None:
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
                ("mean_abs_q", "mean |Q|", True), ("srank2", "SRank of layer 2", False),
                ("elr", "effective learning rate", True), ("ntk_erank", "NTK effective rank", False)]
    fig, axes = plt.subplots(len(ARMS), len(measures), figsize=(18, 10), squeeze=False)
    for i, arm in enumerate(ARMS):
        rho = cfg["arms"][arm]["rho"]
        for j, (key, title, log) in enumerate(measures):
            ax = axes[i][j]
            band(ax, matched(rows, rho, key), "new critics")
            for n, seed in enumerate(cfg["train"]["seeds"]):
                start = [r for r in rows if r["kind"] == "new" and r["seed"] == seed and r["rho"] == rho]
                line = start + arm_rows(rows, arm, seed=seed)
                ax.plot([r["updates"] for r in line], [r[key] for r in line], marker="o", ms=3,
                        color=SEED_COLOURS[n], label=f"seed {seed}")
            ax.set_xscale("symlog", linthresh=500)
            if log:
                ax.set_yscale("log")
            ax.set_title(f"{arm}: {title}")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "trajectories")

    final = cfg["train"]["updates"]
    points = sorted({worst, final})
    fig, axes = plt.subplots(1, len(points), figsize=(5 * len(points), 4), sharey=True, squeeze=False)
    for ax, u in zip(axes[0], points):
        for i, arm in enumerate(ARMS):
            values = [r["score"] for r in arm_rows(rows, arm, u)]
            ax.scatter([i] * len(values), values, color=ARM_COLOURS[arm], s=30)
            if values:
                ax.hlines(mean(values), i - 0.25, i + 0.25, color=ARM_COLOURS[arm])
        ax.set_xticks(range(len(ARMS)), ARMS)
        ax.set_title(f"score at {u} updates")
        band(ax, matched(rows, 1.0), "new critics, rho 1")
    axes[0][0].legend()
    save(fig, "part_a")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(EDITS):
        for n, seed in enumerate(cfg["baseline"]["heldout_seeds"]):
            plain = [r for r in rows if r["kind"] == "heldout" and r["seed"] == seed]
            edited = [r for r in rows if r["kind"] == "edit" and r["edit"] == name and r["seed"] == seed]
            if plain and edited:
                x = i + (n - 1) * 0.2
                ax.plot([x, x], [plain[0]["score"], edited[0]["score"]], color="#999999", lw=1)
                ax.scatter([x], [plain[0]["score"]], color="white", edgecolor=SEED_COLOURS[n], zorder=3)
                ax.scatter([x], [edited[0]["score"]], color=SEED_COLOURS[n], zorder=3,
                           label=f"seed {seed}" if i == 0 else None)
    ax.axhline(mean(r["score"] for r in arm_rows(rows, "A1", worst)), ls="--", color="#666666",
               label="A1 at its worst")
    ax.set_xticks(range(len(EDITS)), EDITS)
    ax.set_ylabel("score (open = unedited, filled = edited)")
    ax.legend()
    save(fig, "part_b")

    frame = c["frame"]
    keys = [("log_feat2", "log feature size h2"), ("log_absQ", "log mean |Q|"), ("srank2", "SRank of layer 2"),
            ("log_elr", "log effective learning rate"), ("ntk_erank", "NTK effective rank")]
    fig, axes = plt.subplots(1, len(keys), figsize=(18, 3.6), squeeze=False)
    for ax, (key, title) in zip(axes[0], keys):
        for group, colour in [("new", "#999999"), *ARM_COLOURS.items()]:
            part = frame[(frame.group == group) & (frame.kind != "reset")]
            ax.scatter(part[key], part.score, s=14, color=colour, label=group)
        part = frame[frame.kind == "edit"]
        ax.scatter(part[key], part.score, s=28, marker="x", color="#191919", label="edits")
        ax.set_xlabel(title)
        ax.set_yscale("log")
    axes[0][0].set_ylabel("score")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "part_c")

    checkpoints = cfg["localize"]["checkpoints"]
    fig, axes = plt.subplots(1, len(ARMS), figsize=(14, 3.6), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], ARMS):
        band(ax, matched(rows, cfg["arms"][arm]["rho"]), "new critics")
        for i, u in enumerate(checkpoints):
            for offset, kind, marker, label in ((-0.15, "arm", "o", "as trained"),
                                                (0.15, "reset", "s", "new output layer")):
                values = [r["score"] for r in arm_rows(rows, arm, u, kind=kind)]
                ax.scatter([i + offset] * len(values), values, marker=marker, edgecolor=ARM_COLOURS[arm],
                           facecolor=ARM_COLOURS[arm] if kind == "arm" else "white",
                           label=label if i == 0 else None)
        ax.set_xticks(range(len(checkpoints)), [str(u) for u in checkpoints])
        ax.set_title(arm)
    axes[0][0].set_ylabel("score")
    axes[0][0].legend(fontsize=7)
    save(fig, "localization")

    fig, axes = plt.subplots(1, len(ARMS), figsize=(16, 3.8), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], ARMS):
        rho = cfg["arms"][arm]["rho"]
        band(ax, matched(rows, rho, "t4_auc"), "new critics", "y")
        band(ax, matched(rows, rho), None, "x")
        for u in cfg["train"]["checkpoints"]:
            mine = arm_rows(rows, arm, u)
            if not mine:
                continue
            x, y = mean(r["score"] for r in mine), mean(r["t4_auc"] for r in mine)
            ax.scatter([x], [y], color=ARM_COLOURS[arm])
            ax.annotate(f"{u // 1000}k" if u >= 1000 else str(u), (x, y), fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(arm)
        ax.set_xlabel("score (T2 final error)")
    axes[0][0].set_ylabel("T4 AUC")
    axes[0][0].legend(fontsize=7)
    save(fig, "t4")


def main() -> None:
    cfg = load_config()
    rows = load_rows(RESULTS / "tests")
    worst = worst_checkpoint(rows, cfg)
    a = part_a(rows, cfg, worst)
    loc = localization(rows, cfg)
    when = timing(rows, cfg)
    b = part_b(rows, cfg, worst)
    c = part_c(rows, cfg)
    c["frame"].drop(columns=["group"]).to_csv(RESULTS / "tests.csv", index=False)
    (RESULTS / "summary.md").write_text(summary(rows, cfg, worst, a, loc, when, b, c), encoding="utf-8")
    plots(rows, cfg, worst, c)
    print(f"wrote {RESULTS / 'summary.md'}, tests.csv and plots")


if __name__ == "__main__":
    main()
