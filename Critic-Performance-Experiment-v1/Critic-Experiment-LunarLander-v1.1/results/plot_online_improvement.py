"""Better online-sweep plot.

The old online_sweep.png plotted eval_return vs. online step within a branch,
but online_steps == eval_every == 250k here, so every branch has exactly one
eval point - the line degenerates to a single dot per branch and the plot
shows nothing.

What actually matters is: for each offline checkpoint, how much did online
fine-tuning move the needle? This plots pre-branch return (dashed) and
post-branch return (solid) vs. offline checkpoint step, one pair of lines per
algorithm, mean +/- std across the 3 seeds. The vertical gap between the
dashed and solid line at each checkpoint step *is* delta_return.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import analysis as A

BRANCHES_DIR = os.path.join(os.path.dirname(__file__), "merged", "branches")
OUT_PATH = os.path.join(os.path.dirname(__file__), "online_improvement.png")

colors = {"cal_ql": "tab:blue", "iql": "tab:orange"}
fig, ax = plt.subplots(figsize=(8.5, 5.5))

for backbone in ["cal_ql", "iql"]:
    branch_sets = A.load_branch_files(BRANCHES_DIR, backbone)
    seeds = sorted(branch_sets)
    checkpoint_steps = sorted(branch_sets[seeds[0]].keys())
    color = colors[backbone]

    pre_mean, pre_std, post_mean, post_std = [], [], [], []
    for step in checkpoint_steps:
        pre = [branch_sets[s][step]["pre_branch_return"] for s in seeds]
        post = [branch_sets[s][step]["online_history"][-1]["eval_return"] for s in seeds]
        pre_mean.append(np.mean(pre)); pre_std.append(np.std(pre))
        post_mean.append(np.mean(post)); post_std.append(np.std(post))

    ax.errorbar(checkpoint_steps, pre_mean, yerr=pre_std, marker="o", linestyle="--",
                color=color, alpha=0.6, label=f"{backbone} pre-branch (before online FT)")
    ax.errorbar(checkpoint_steps, post_mean, yerr=post_std, marker="o", linestyle="-",
                color=color, label=f"{backbone} post-branch (after 250k online steps)")

    # shade the gap so the improvement is visually obvious
    ax.fill_between(checkpoint_steps, pre_mean, post_mean, color=color, alpha=0.08)

ax.set_xlabel("offline checkpoint step (where the branch started)")
ax.set_ylabel("eval return")
ax.set_title("Online fine-tuning improvement by offline checkpoint\n(dashed = before, solid = after; shaded gap = delta_return; +/-1 std over 3 seeds)", fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_PATH, dpi=150)
print(f"Saved {OUT_PATH}")
