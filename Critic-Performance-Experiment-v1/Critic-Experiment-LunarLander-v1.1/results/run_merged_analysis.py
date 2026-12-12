"""Driver for analyzing the 6 merged LunarLander v1.1 runs (cal_ql/iql x seed0-2).
Reuses scripts/analysis.py's functions against results/merged/."""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import analysis as A

HISTORY_DIR = os.path.join(os.path.dirname(__file__), "merged")
BRANCHES_DIR = os.path.join(os.path.dirname(__file__), "merged", "branches")
OUT_DIR = os.path.dirname(__file__)

sweep_backbones = ["cal_ql", "iql"]

all_correlations = {}

for backbone in sweep_backbones:
    histories = A.load_history_files(HISTORY_DIR, backbone)
    branch_sets = A.load_branch_files(BRANCHES_DIR, backbone)
    seeds = sorted(set(histories) & set(branch_sets))
    print(f"\n=== {backbone}: {len(seeds)} seeds with history+branch data: {seeds} ===")
    checkpoint_steps = sorted(branch_sets[seeds[0]].keys())

    pooled_metric = {name: [] for name in A.PLASTICITY_METRICS}
    pooled_delta, pooled_auc = [], []
    metric_by_step = {name: [] for name in A.PLASTICITY_METRICS}
    delta_by_step, auc_by_step = [], []

    for step in checkpoint_steps:
        for name, fn in A.PLASTICITY_METRICS.items():
            vals = []
            for seed in seeds:
                entry = next((e for e in histories[seed] if e["step"] == step), None)
                if entry is None:
                    continue
                v = fn(entry)
                vals.append(v)
                pooled_metric[name].append(v)
            metric_by_step[name].append(vals)

        deltas, aucs = [], []
        for seed in seeds:
            branch = branch_sets[seed].get(step)
            m = A.improvement_metrics(branch)
            deltas.append(m["delta_return"])
            aucs.append(m["auc"])
            pooled_delta.append(m["delta_return"])
            pooled_auc.append(m["auc"])
        delta_by_step.append(deltas)
        auc_by_step.append(aucs)

    import matplotlib.pyplot as plt
    n_metrics = len(A.PLASTICITY_METRICS)
    fig, axes = plt.subplots(3, n_metrics, figsize=(3.2 * n_metrics, 3.3 * 3), squeeze=False)

    for col, (name, values) in enumerate(metric_by_step.items()):
        mean = [np.mean(v) if v else np.nan for v in values]
        std = [np.std(v) if v else np.nan for v in values]
        ax = axes[0][col]
        ax.errorbar(checkpoint_steps, mean, yerr=std, marker="o", color="tab:blue")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("offline step")

    for col in range(n_metrics):
        ax = axes[1][col]
        if col == 0:
            mean = [np.mean(v) if v else np.nan for v in delta_by_step]
            std = [np.std(v) if v else np.nan for v in delta_by_step]
            ax.errorbar(checkpoint_steps, mean, yerr=std, marker="o", color="tab:red")
            ax.set_title("delta_return vs offline step", fontsize=9)
        elif col == 1:
            mean = [np.mean(v) if v else np.nan for v in auc_by_step]
            std = [np.std(v) if v else np.nan for v in auc_by_step]
            ax.errorbar(checkpoint_steps, mean, yerr=std, marker="o", color="tab:orange")
            ax.set_title("auc vs offline step", fontsize=9)
        else:
            ax.axis("off")
        if col < 2:
            ax.set_xlabel("offline step")

    corrs = {}
    for col, (name, values) in enumerate(pooled_metric.items()):
        ax = axes[2][col]
        ax.scatter(values, pooled_delta, s=15)
        r = A.pearson(values, pooled_delta)
        rho = A.spearman(values, pooled_delta)
        corrs[name] = {"pearson": r, "spearman": rho}
        ax.set_title(f"pearson={r:.2f} spearman={rho:.2f}", fontsize=9)
        ax.set_xlabel(name)
        if col == 0:
            ax.set_ylabel("delta_return")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, f"plasticity_analysis_{backbone}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")

    print(f"Correlations with delta_return (pooled across checkpoints x seeds, n={len(pooled_delta)}):")
    for name, c in corrs.items():
        print(f"  {name}: pearson={c['pearson']:.3f}  spearman={c['spearman']:.3f}")

    all_correlations[backbone] = {
        "corrs": corrs,
        "checkpoint_steps": checkpoint_steps,
        "offline_return_mean": [float(np.mean([e["eval_return"] for seed in seeds for e in histories[seed] if e["step"] == step])) for step in checkpoint_steps],
        "delta_mean": [float(np.mean(v)) for v in delta_by_step],
        "delta_std": [float(np.std(v)) for v in delta_by_step],
        "auc_mean": [float(np.mean(v)) for v in auc_by_step],
    }

results_by_backbone = {b: r for b in sweep_backbones if (r := A.seed_results_from_history_files(HISTORY_DIR, b))}
A.plot_offline_sweep(results_by_backbone, os.path.join(OUT_DIR, "offline_sweep.png"))

branches_by_backbone = {b: r for b in sweep_backbones if (r := A.seed_branches_from_branch_files(BRANCHES_DIR, b))}
A.plot_online_sweep(branches_by_backbone, os.path.join(OUT_DIR, "online_sweep.png"))

with open(os.path.join(OUT_DIR, "correlation_summary.json"), "w") as f:
    json.dump(all_correlations, f, indent=2)
print("\nSaved correlation_summary.json")
