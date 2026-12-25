#!/usr/bin/env python3
"""Figure for the v3 latent action-discrimination diagnosis."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
d = json.loads((ROOT / "results/task9_value_v3/latent_action_diagnostic.json").read_text())
out = ROOT / "docs/创新点/fig_task9_value_v3_latent_action_diagnosis.png"
Ls = [10, 16, 24, 32]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))

# mean vs dev at L=24
x = np.arange(3); w = 0.36
names = ["correct", "random", "opposite"]
mean = [d["per_l"]["24"]["mean_l1_" + {"correct":"corr","random":"rand","opposite":"opp"}[v]] for v in names]
dev = [d["per_l"]["24"]["dev_l1_" + {"correct":"corr","random":"rand","opposite":"opp"}[v]] for v in names]
axes[0].bar(x - w/2, mean, w, color="#2a6f97", label="token-mean L1")
axes[0].bar(x + w/2, dev, w, color="#c0392b", label="token-deviation L1")
axes[0].set_xticks(x); axes[0].set_xticklabels(names); axes[0].set_title("L=24 latent gap components")
axes[0].legend(fontsize=7, frameon=False); axes[0].grid(axis="y", alpha=0.2)

# action effect decomposition across L
m = [d["per_l"][str(L)]["action_mean_l1"] for L in Ls]
dv = [d["per_l"][str(L)]["action_dev_l1"] for L in Ls]
axes[1].plot(Ls, m, "o-", color="#2a6f97", label="mean component")
axes[1].plot(Ls, dv, "o-", color="#c0392b", label="deviation component")
axes[1].set_xticks(Ls); axes[1].set_title("correct-minus-random latent effect")
axes[1].set_xlabel("L"); axes[1].legend(fontsize=7, frameon=False); axes[1].grid(alpha=0.2)

# state probe
vals = [d["per_l"]["24"]["state_mae_target"], d["per_l"]["24"]["state_mae_corr"], d["per_l"]["24"]["state_mae_rand"], d["per_l"]["24"]["state_mae_opp"]]
labels = ["true target", "correct", "random", "opposite"]
axes[2].bar(np.arange(4), vals, color=["#7f8c8d", "#2a6f97", "#d68910", "#c0392b"])
axes[2].set_xticks(np.arange(4)); axes[2].set_xticklabels(labels)
axes[2].set_title("state probe MAE from predicted latent (L=24)")
axes[2].grid(axis="y", alpha=0.2)
fig.suptitle("v3 latent action discrimination diagnosis", y=1.02)
fig.tight_layout(); fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
print("wrote", out)
