#!/usr/bin/env python3
"""Final K-metric and action-control figures for v3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/eval_seed0_best_all.json")
    ap.add_argument("--action", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/action_control_seed0_best.json")
    ap.add_argument("--out-dir", default="/root/workspace/wm_robust_vla/docs/创新点")
    args = ap.parse_args()
    d = json.loads(Path(args.eval).read_text())
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    Ks = list(range(1, 7))
    pmae = [d["K"][str(k)]["steps"][str(k)]["progress"]["mae"] for k in Ks]
    l1 = [d["K"][str(k)]["steps"][str(k)]["latent"]["l1"] for k in Ks]
    pl1 = [d["K"][str(k)]["steps"][str(k)]["latent"]["persist_l1"] for k in Ks]
    rmae = [d["K"][str(k)]["steps"][str(k)]["reward"]["mae"] for k in Ks]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1))
    axes[0].plot(Ks, pmae, "o-", color="#c0392b", lw=1.4, ms=5); axes[0].set_title("progress MAE")
    axes[1].plot(Ks, l1, "o-", color="#2a6f97", lw=1.4, ms=5, label="v3 latent")
    axes[1].plot(Ks, pl1, "--", color="#7f8c8d", lw=1.1, label="persistence")
    axes[1].set_title("latent L1 (lower is better)"); axes[1].legend(fontsize=7, frameon=False)
    axes[2].plot(Ks, rmae, "o-", color="#7d3c98", lw=1.4, ms=5); axes[2].set_title("reward MAE")
    for ax in axes:
        ax.set_xticks(Ks); ax.set_xlabel("K"); ax.grid(alpha=0.2)
    fig.suptitle("Final-step error vs K (v3, pure latent)", y=1.02)
    fig.tight_layout(); fig.savefig(out / "fig_task9_value_v3_k_metrics.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    a = json.loads(Path(args.action).read_text())["per_l"]
    Ls = [L for L in range(10, 33)]
    variants = ["correct", "opposite", "random"]
    labels = ["correct", "opposite", "random"]
    colors = ["#2a6f97", "#c0392b", "#d68910"]
    pmae = [np.mean([a[str(L)]["variants"][v]["p1_mae"] for L in Ls]) for v in variants]
    latent = [np.mean([a[str(L)]["variants"][v]["latent_l1"] for L in Ls]) for v in variants]
    x = np.arange(len(variants)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(x - w / 2, pmae, w, color="#2a6f97", label="p1 MAE")
    ax.bar(x + w / 2, latent, w, color="#c0392b", label="latent L1")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("error (L=10..32 mean)"); ax.set_title("v3 action control (K=1, latent-only)")
    ax.grid(axis="y", alpha=0.2); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_task9_value_v3_action_control.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    print("saved to", out)


if __name__ == "__main__":
    main()
