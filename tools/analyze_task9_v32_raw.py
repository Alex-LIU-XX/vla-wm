#!/usr/bin/env python3
"""Analyze the v3.2 raw-action fine-tune on the G0.5 branch-ranking pilot."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
BASE = ROOT / "results/g05_task9_action_scoring"
OUT = ROOT / "docs/创新点/fig_task9_v32_raw_ranking.png"

for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def main():
    d = json.loads((BASE / "raw_action_v32_scoring.json").read_text())
    keys = ["C2_state_delta_ckpt_zeroshot", "v32_raw_last", "v32_raw_best", "v32_raw_best_branch"]
    labels = ["C2\n(state-δ ckpt,\nraw eval)", "v3.2 raw\nlast", "v3.2 raw\nbest core", "v3.2 raw\nbest branch"]
    colors = ["#2563eb", "#0f766e", "#14b8a6", "#f59e0b"]

    rows = []
    for k in keys:
        r = d[k]
        rows.append({"name": k, "top1": r["top1"], "pairwise": r["pairwise"],
                     "spearman": r["spearman_delta"]})
    (BASE / "v32_raw_summary.json").write_text(json.dumps(rows, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=180,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    x = np.arange(len(keys)); w = 0.35
    t1 = [d[k]["top1"] for k in keys]
    pw = [d[k]["pairwise"] for k in keys]
    b1 = ax.bar(x - w / 2, t1, w, color="#2563eb", label="Top-1 true-best")
    b2 = ax.bar(x + w / 2, pw, w, color="#0e9384", label="Pairwise")
    for b, v in zip(b1, t1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, pw):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(1 / 3, ls="--", lw=0.9, color="#98a2b3")
    ax.axhline(0.5, ls=":", lw=0.9, color="#98a2b3")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1); ax.set_ylabel("correct rate", fontsize=9)
    ax.set_title("G0.5 raw-action ranking", fontsize=11)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    ax = axes[1]
    rho = [d[k]["spearman_delta"] for k in keys]
    bars = ax.bar(x, rho, color=colors, width=0.6)
    for b, v in zip(bars, rho):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 0.72); ax.set_ylabel("Spearman Δp vs Δqpos", fontsize=9)
    ax.set_title("Predicted action effect rank correlation", fontsize=11)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    fig.suptitle("v3.2 raw-action 微调：Top-1 / Pairwise 保持，但 Spearman 没有提升",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
