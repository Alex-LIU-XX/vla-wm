#!/usr/bin/env python3
"""Loss/error/progress figures for the deterministic-state v2 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def rolling(y, window):
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return y
    return np.convolve(y, np.ones(window) / window, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-prefix", required=True)
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--fig-dir", default=str(Path("/root/workspace/wm_robust_vla/docs/创新点")))
    args = ap.parse_args()
    train = read_jsonl(args.log_prefix + "_train.jsonl")
    vals = read_jsonl(args.log_prefix + "_val.jsonl")
    m = json.loads(Path(args.eval_json).read_text())
    out = Path(args.fig_dir); out.mkdir(parents=True, exist_ok=True)

    # total loss
    tsteps = np.array([r["step"] for r in train])
    tvals = np.array([r["total"] for r in train])
    sm = rolling(tvals, 50)
    vsteps = [v["step"] for v in vals]
    vmean = [v["val"]["mean_total"] for v in vals]
    best_i = int(np.argmin(vmean))

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.plot(tsteps[len(tsteps) - len(sm):], sm, lw=1.0, color="#2a6f97", label="train total (MA 50)")
    ax.plot(vsteps, vmean, "o-", ms=3.5, lw=1.2, color="#c0392b", label="val mean K=0..6")
    ax.axvline(vsteps[best_i], color="#7f8c8d", lw=0.8, ls=":")
    ax.annotate(f"best step {vsteps[best_i]}", (vsteps[best_i], ax.get_ylim()[1]),
                xytext=(-4, -10), textcoords="offset points", ha="right", va="top",
                fontsize=8, color="#555555")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("weighted total loss")
    ax.set_title("Training and validation total loss (v2, K=0..6)")
    ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_task9_value_v2_loss_total.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # components, K>0 to avoid K=0 reward/cum zero
    trk = [r for r in train if r["K"] > 0]
    xs = np.array([r["step"] for r in trk])
    comps = [("dyn", "visual L1"), ("value", "value"), ("reward", "reward"), ("cum", "cumulative reward")]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8))
    for ax, (c, title) in zip(axes.flat, comps):
        y = np.array([r[c] for r in trk])
        sm = rolling(y, 50)
        ax.plot(xs[len(xs) - len(sm):], sm, lw=1.0, color="#2a6f97", label="train K>0 (MA 50)")
        vv = [float(np.mean([v["val"][str(K)][c] for K in range(1, 7)])) for v in vals]
        ax.plot(vsteps, vv, "o-", ms=3.0, lw=1.0, color="#c0392b", label="val mean K=1..6")
        ax.set_title(title); ax.set_xlabel("step"); ax.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Training and validation loss components (v2)", y=0.99)
    fig.tight_layout(); fig.savefig(out / "fig_task9_value_v2_loss_components.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # K=1..6 final-step metrics
    ks = list(range(1, 7))
    vis = [m["K"][str(k)]["steps"][str(k)]["visual"]["l1"] for k in ks]
    prog = [m["K"][str(k)]["steps"][str(k)]["progress"]["mae"] for k in ks]
    rew = [m["K"][str(k)]["steps"][str(k)]["reward"]["mae"] for k in ks]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1))
    for ax, y, title, color in zip(axes, [vis, prog, rew],
                                   ["visual L1", "progress MAE", "reward MAE"],
                                   ["#2a6f97", "#c0392b", "#7d3c98"]):
        ax.plot(ks, y, "o-", lw=1.4, ms=5, color=color)
        ax.set_xticks(ks); ax.set_xlabel("K"); ax.set_title(title); ax.grid(alpha=0.2)
    fig.suptitle("Final-step error vs K (v2)", y=1.02)
    fig.tight_layout(); fig.savefig(out / "fig_task9_value_v2_k_metrics.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # episode progress
    ec = m.get("episode_curves", {})
    eps = sorted(int(e) for e in ec)
    fig, axes = plt.subplots(1, len(eps), figsize=(3.0 * len(eps), 3.0), sharey=True)
    if len(eps) == 1:
        axes = [axes]
    for ax, e in zip(axes, eps):
        d = ec[str(e)]
        prog_true = np.asarray(d["episode_progress"], dtype=float)
        ax.plot(np.arange(len(prog_true)), prog_true, lw=1.3, color="#4d4d4d", label="true progress")
        fr = np.asarray(d["frames"]); pr = np.asarray(d["pred_progress"])
        ax.plot(fr, pr, "o-", ms=4.0, lw=1.1, color="#c0392b", label="predicted p0..p3")
        for k, (x, y) in enumerate(zip(fr, pr)):
            ax.annotate(f"p{k}", (x, y), xytext=(2, 3), textcoords="offset points", fontsize=7, color="#7b241c")
        ax.set_title(f"val episode {e}"); ax.set_xlabel("20 Hz frame"); ax.grid(alpha=0.2)
    axes[0].set_ylabel("progress"); axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "fig_task9_value_v2_episode_progress.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    print("figures saved to", out)


if __name__ == "__main__":
    main()
