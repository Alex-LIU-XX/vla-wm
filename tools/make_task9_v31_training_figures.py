#!/usr/bin/env python3
"""Loss/validation curves for a task-9 v3.1 training run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
OUT = ROOT / "docs/创新点"


def rolling(x, k=50):
    x = np.asarray(x, float)
    if len(x) == 0:
        return x
    xp = np.pad(x, (min(k - 1, len(x) - 1), 0), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")[-len(x):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--dir", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31")
    ap.add_argument("--prefix", default="fig_task9_v31")
    args = ap.parse_args()
    D = Path(args.dir)
    tr = [json.loads(l) for l in open(D / f"{args.run}_train.jsonl") if l.strip()]
    va = [json.loads(l) for l in open(D / f"{args.run}_val.jsonl") if l.strip()]
    step = np.array([r["step"] for r in tr])
    src = np.array([r.get("source", "demo") for r in tr])

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), dpi=160)
    ax = axes[0]
    for s in ["demo", "random", "branch"]:
        m = src == s
        if m.any():
            ax.plot(step[m], rolling(np.array([tr[i]["total"] for i in np.where(m)[0]]), args.window),
                    label=f"train {s}", lw=1.2)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_title("train total (rolling mean)")
    ax.legend(); ax.grid(alpha=.3)
    ax = axes[1]
    vs = [r["step"] for r in va]
    ax.plot(vs, [r["val"]["mean_total"] for r in va], marker="o", label="val mean total")
    if "mean_core" in va[0]["val"]:
        ax.plot(vs, [r["val"]["mean_core"] for r in va], marker="o", label="val mean core")
    ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.set_title("validation")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / f"{args.prefix}_{args.tag}_loss_total.png", bbox_inches="tight")
    plt.close(fig)

    comps = [("latent", "latent"), ("value", "value"), ("reward", "reward"), ("cum", "cum"),
             ("rank", "rank"), ("rank_dev", "rank_dev"), ("state", "state")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), dpi=160)
    axes = axes.ravel()
    for ax, (key, label) in zip(axes, comps):
        for s in ["demo", "random", "branch"]:
            m = src == s
            if m.any():
                vals = np.array([tr[i].get(key, 0.0) for i in np.where(m)[0]], float)
                ax.plot(step[m], rolling(vals, args.window), label=s, lw=1.0)
        ax.set_title(label); ax.grid(alpha=.3); ax.set_xlabel("step")
    axes[-1].axis("off")
    axes[4].legend()
    fig.tight_layout(); fig.savefig(OUT / f"{args.prefix}_{args.tag}_loss_components.png", bbox_inches="tight")
    plt.close(fig)

    if "branch" in va[0]["val"]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), dpi=160)
        ax = axes[0]
        ax.plot(vs, [r["val"]["branch"]["match_full"] for r in va], marker="o", label="target match full")
        ax.plot(vs, [r["val"]["branch"]["match_dev"] for r in va], marker="o", label="target match dev")
        ax.axhline(1/3, ls="--", c="gray", lw=1, label="chance 1/3")
        ax.set_title("branch action-target matching"); ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=.3)
        ax = axes[1]
        for k in ["corr_l1", "opp_l1", "rand_l1"]:
            ax.plot(vs, [r["val"]["branch"][k] for r in va], marker="o", label=k)
        ax.set_title("branch latent L1"); ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=.3)
        ax = axes[2]
        for k in ["corr_dev", "opp_dev", "rand_dev"]:
            ax.plot(vs, [r["val"]["branch"][k] for r in va], marker="o", label=k)
        ax.set_title("branch token-deviation L1"); ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(OUT / f"{args.prefix}_{args.tag}_val_branch.png", bbox_inches="tight")
        plt.close(fig)

    if "random" in va[0]["val"]:
        fig, ax = plt.subplots(figsize=(7, 3.5), dpi=160)
        for K in ["1", "2"]:
            ax.plot(vs, [r["val"]["random"][K]["latent_l1"] for r in va], marker="o", label=f"random K={K}")
            ax.plot(vs, [r["val"]["random"][K]["persist_l1"] for r in va], ls="--", label=f"persistence K={K}")
        ax.set_xlabel("step"); ax.set_ylabel("latent L1"); ax.set_title("held-out random-arm trajectories")
        ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(OUT / f"{args.prefix}_{args.tag}_val_random.png", bbox_inches="tight")
        plt.close(fig)
    print("wrote figures", args.tag)


if __name__ == "__main__":
    main()
