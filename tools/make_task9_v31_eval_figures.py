#!/usr/bin/env python3
"""K-metric / action-control / branch / random figures for a v3.1 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/root/workspace/wm_robust_vla/docs/创新点")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--action", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--branch", default="")
    ap.add_argument("--random", default="")
    args = ap.parse_args()
    d = json.loads(Path(args.eval).read_text())
    Ks = list(range(1, 7))
    pmae = [d["K"][str(k)]["steps"][str(k)]["progress"]["mae"] for k in Ks]
    l1 = [d["K"][str(k)]["steps"][str(k)]["latent"]["l1"] for k in Ks]
    pl1 = [d["K"][str(k)]["steps"][str(k)]["latent"]["persist_l1"] for k in Ks]
    rmae = [d["K"][str(k)]["steps"][str(k)]["reward"]["mae"] for k in Ks]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1), dpi=160)
    axes[0].plot(Ks, pmae, "o-", color="#c0392b", lw=1.4, ms=5); axes[0].set_title("progress MAE")
    axes[1].plot(Ks, l1, "o-", color="#2a6f97", lw=1.4, ms=5, label="model")
    axes[1].plot(Ks, pl1, "--", color="#7f8c8d", lw=1.1, label="persistence")
    axes[1].set_title("latent L1"); axes[1].legend(fontsize=7, frameon=False)
    axes[2].plot(Ks, rmae, "o-", color="#7d3c98", lw=1.4, ms=5); axes[2].set_title("reward MAE")
    for ax in axes:
        ax.set_xticks(Ks); ax.set_xlabel("K"); ax.grid(alpha=0.2)
    fig.suptitle(f"Final-step error vs K ({args.tag})", y=1.02)
    fig.tight_layout(); fig.savefig(OUT / f"fig_task9_v31_{args.tag}_k_metrics.png", bbox_inches="tight"); plt.close(fig)

    a = json.loads(Path(args.action).read_text())["per_l"]
    Ls = list(range(10, 33))
    variants = ["correct", "opposite", "random"]
    pmae = [np.mean([a[str(L)]["variants"][v]["p1_mae"] for L in Ls]) for v in variants]
    latent = [np.mean([a[str(L)]["variants"][v]["latent_l1"] for L in Ls]) for v in variants]
    x = np.arange(len(variants)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
    ax.bar(x - w / 2, pmae, w, color="#2a6f97", label="p1 MAE")
    ax.bar(x + w / 2, latent, w, color="#c0392b", label="latent L1")
    ax.set_xticks(x); ax.set_xticklabels(variants)
    ax.set_ylabel("error (L=10..32 mean)"); ax.set_title(f"{args.tag} action control (K=1, latent-only)")
    ax.grid(axis="y", alpha=0.2); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / f"fig_task9_v31_{args.tag}_action_control.png", bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), dpi=160)
    for v, c in zip(variants, ["#2a6f97", "#c0392b", "#d68910"]):
        axes[0].plot(Ls, [a[str(L)]["variants"][v]["p1_mae"] for L in Ls], "o-", ms=2, color=c, label=v)
        axes[1].plot(Ls, [a[str(L)]["variants"][v]["latent_l1"] for L in Ls], "o-", ms=2, color=c, label=v)
    axes[0].set_title("p1 MAE vs L"); axes[1].set_title("latent L1 vs L")
    for ax in axes:
        ax.set_xlabel("L"); ax.grid(alpha=0.25); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / f"fig_task9_v31_{args.tag}_action_control_curves.png", bbox_inches="tight"); plt.close(fig)

    if args.branch:
        b = json.loads(Path(args.branch).read_text())
        per = b["per_l"]; Ls = sorted(int(k) for k in per)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), dpi=160)
        axes[0].plot(Ls, [per[str(L)]["match_full"] for L in Ls], "o-", ms=3, label="target match full")
        axes[0].plot(Ls, [per[str(L)]["match_dev"] for L in Ls], "o-", ms=3, label="target match dev")
        axes[0].axhline(1/3, ls="--", c="gray", lw=1, label="chance")
        axes[0].set_title("action-target matching"); axes[0].legend(fontsize=7, frameon=False)
        for name in ["correct", "opposite", "random"]:
            axes[1].plot(Ls, [per[str(L)]["latent_l1"][name] for L in Ls], "o-", ms=3, label=name)
            axes[2].plot(Ls, [per[str(L)]["latent_dev"][name] for L in Ls], "o-", ms=3, label=name)
        axes[1].set_title("latent L1 to own target"); axes[2].set_title("token-deviation L1")
        for ax in axes:
            ax.set_xlabel("L"); ax.grid(alpha=0.25); ax.legend(fontsize=7, frameon=False)
        fig.suptitle(f"{args.tag} true counterfactual branches", y=1.02)
        fig.tight_layout(); fig.savefig(OUT / f"fig_task9_v31_{args.tag}_branch.png", bbox_inches="tight"); plt.close(fig)

    if args.random:
        r = json.loads(Path(args.random).read_text())["per_l"]
        Ls = sorted(int(k) for k in r)
        fig, ax = plt.subplots(figsize=(7, 3.4), dpi=160)
        ax.plot(Ls, [r[str(L)]["K1_l1"] for L in Ls], "o-", label="K=1")
        ax.plot(Ls, [r[str(L)]["K2_l1"] for L in Ls], "o-", label="K=2")
        ax.plot(Ls, [r[str(L)]["persist_l1"] for L in Ls], "--", label="persistence")
        ax.set_xlabel("L"); ax.set_ylabel("latent L1"); ax.set_title(f"{args.tag} held-out random-arm")
        ax.legend(); ax.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig(OUT / f"fig_task9_v31_{args.tag}_random.png", bbox_inches="tight"); plt.close(fig)
    print("wrote eval figures", args.tag)


if __name__ == "__main__":
    main()
