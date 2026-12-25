#!/usr/bin/env python3
"""Figures for the task-9 v3.1 data collection report (CPU only)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path("/root/workspace/wm_robust_vla")
D = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT = ROOT / "docs/创新点"


def main():
    s = np.load(D / "task9_20hz/state7.npy"); ep = np.load(D / "task9_20hz/episode.npy")
    rs = np.load(D / "task9_v31/random_state7.npy"); rep = np.load(D / "task9_v31/random_episode.npy")
    tra = np.isin(ep, list(range(383, 428)))
    rtr = np.isin(rep, list(range(1000, 1040)))
    rng = np.random.default_rng(0)
    demo_idx = rng.choice(np.where(tra)[0], size=min(2000, tra.sum()), replace=False)
    rand_idx = rng.choice(np.where(rtr)[0], size=min(2000, rtr.sum()), replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=160)
    ax = axes[0, 0]
    ax.scatter(s[demo_idx, 0], s[demo_idx, 1], s=3, alpha=0.35, label="45 demos", rasterized=True)
    ax.scatter(rs[rand_idx, 0], rs[rand_idx, 1], s=3, alpha=0.25, label="50 random", rasterized=True)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("EEF x-y coverage"); ax.legend(markerscale=4)
    ax = axes[0, 1]
    ax.scatter(s[demo_idx, 0], s[demo_idx, 2], s=3, alpha=0.35, rasterized=True)
    ax.scatter(rs[rand_idx, 0], rs[rand_idx, 2], s=3, alpha=0.25, rasterized=True)
    ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)"); ax.set_title("EEF x-z coverage")
    ax = axes[1, 0]
    ax.scatter(s[demo_idx, 4], s[demo_idx, 5], s=3, alpha=0.35, rasterized=True)
    ax.scatter(rs[rand_idx, 4], rs[rand_idx, 5], s=3, alpha=0.25, rasterized=True)
    ax.set_xlabel("pitch (rad)"); ax.set_ylabel("yaw (rad)"); ax.set_title("orientation coverage")
    ax = axes[1, 1]
    names = ["x", "y", "z", "roll", "pitch", "yaw", "grip"]
    ad = np.abs(np.load(D / "task9_20hz/action_delta.npy")[tra]).mean(0)
    ar = np.abs(np.load(D / "task9_v31/random_action_delta.npy")[rtr]).mean(0)
    x = np.arange(7)
    ax.bar(x - 0.2, ad, width=0.4, label="demos")
    ax.bar(x + 0.2, ar, width=0.4, label="random")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_yscale("log")
    ax.set_ylabel("mean |action delta| (log)"); ax.set_title("action magnitude"); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_task9_v31_data_coverage.png", bbox_inches="tight")
    plt.close(fig)

    # branch divergence curves
    stats = json.load(open(ROOT / "results/task9_v31_data_stats.json"))["branch_divergence"]
    Ls = sorted(int(k) for k in stats)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), dpi=160)
    for ax, key, ylabel in [(axes[0], "pos", "mean EEF distance (m)"),
                            (axes[1], "ori", "mean |Euler diff| (rad)"),
                            (axes[2], "grip", "mean |gripper diff|")]:
        ax.plot(Ls, [stats[str(L)][key] for L in Ls], marker="o", ms=3)
        ax.set_xlabel("L (20 Hz steps)"); ax.set_ylabel(ylabel); ax.grid(alpha=.3)
        ax.set_title(f"correct vs negative branch: {key}")
    fig.tight_layout()
    fig.savefig(OUT / "fig_task9_v31_branch_divergence.png", bbox_inches="tight")
    plt.close(fig)

    # branch example frames (ep428, second branch point, L=32)
    raw = D / "task9_v31/raw"
    bep = np.load(raw / "branch_episode.npy"); bp = np.load(raw / "branch_point.npy")
    frames = np.load(raw / "branch_frames_256.npy", mmap_mode="r")
    idx = int(np.where((bep == 428) & (bp == 46))[0][0])
    base = idx * 70
    imgs = [frames[base], frames[base + 23], frames[base + 46], frames[base + 69]]
    titles = ["start", "correct future (L=32)", "opposite future", "random future"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), dpi=160)
    for ax, im, t in zip(axes, imgs, titles):
        ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_task9_v31_branch_example.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote data figures")


if __name__ == "__main__":
    main()
