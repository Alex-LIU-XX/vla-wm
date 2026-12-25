#!/usr/bin/env python3
"""Make loss-curve, progress and error-growth figures for the task-9 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def rolling(y, window):
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return np.arange(1, len(y) + 1), y
    kernel = np.ones(window) / window
    sm = np.convolve(y, kernel, mode="valid")
    return np.arange(window, len(y) + 1), sm


def val_table(vals):
    steps = [v["step"] for v in vals]
    out = {c: [] for c in ("dyn", "state", "value", "reward", "cum", "total")}
    for v in vals:
        for c in out:
            if c == "total":
                out[c].append(v["val"]["mean_total"])
            else:
                out[c].append(float(np.mean([v["val"][str(K)][c] for K in (1, 2, 3)])))
    return steps, out


def plot_losses(train, vals, out_dir):
    steps = [r["step"] for r in train]
    ts, tv = val_table(vals)
    best_i = int(np.argmin(tv["total"]))
    best_step = ts[best_i]

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x, y = rolling([r["total"] for r in train], 50)
    ax.plot(x, y, lw=1.0, color="#2a6f97", label="train total (MA 50)")
    ax.plot(ts, tv["total"], "o-", ms=3.5, lw=1.2, color="#c0392b", label="val mean total")
    for K in (1, 2, 3):
        ax.plot(ts, [v["val"][str(K)]["total"] for v in vals], "--", lw=0.8, alpha=0.45,
                label=f"val K={K}")
    ax.axvline(best_step, color="#7f8c8d", lw=0.8, ls=":")
    ax.annotate(f"best step {best_step}", (best_step, ax.get_ylim()[1]), xytext=(-4, -10),
                textcoords="offset points", ha="right", va="top", fontsize=8, color="#555555")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("weighted total loss")
    ax.set_title("Training and validation total loss")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    p = out_dir / "fig_task9_value_loss_total.png"
    fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)

    comps = [("dyn", "visual L1"), ("state", "state delta"), ("value", "value"),
             ("reward", "reward"), ("cum", "cumulative reward")]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
    for ax, (c, title) in zip(axes.flat, comps):
        x, y = rolling([r[c] for r in train], 50)
        ax.plot(x, y, lw=1.0, color="#2a6f97", label="train (MA 50)")
        ax.plot(ts, tv[c], "o-", ms=3.0, lw=1.0, color="#c0392b", label="val mean")
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Training and validation loss components", y=0.99)
    fig.tight_layout()
    p = out_dir / "fig_task9_value_loss_components.png"
    fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return best_step


def plot_progress(metrics, out_dir):
    ec = metrics.get("episode_curves", {})
    if not ec:
        return
    eps = sorted(int(e) for e in ec)
    n = len(eps)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, e in zip(axes, eps):
        d = ec[str(e)]
        prog = np.asarray(d["episode_progress"], dtype=float)
        ax.plot(np.arange(len(prog)), prog, lw=1.3, color="#4d4d4d", label="true progress")
        fr = np.asarray(d["frames"])
        pr = np.asarray(d["pred_progress"])
        ax.plot(fr, pr, "o-", ms=4.0, lw=1.1, color="#c0392b", label="predicted p0..p3")
        for k, (x, y) in enumerate(zip(fr, pr)):
            ax.annotate(f"p{k}", (x, y), xytext=(2, 3), textcoords="offset points", fontsize=7, color="#7b241c")
        ax.set_title(f"val episode {e}")
        ax.set_xlabel("20 Hz frame")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("progress")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    p = out_dir / "fig_task9_value_episode_progress.png"
    fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)


def plot_error_growth(metrics, out_dir):
    data = {}
    for K in (1, 2, 3):
        d = metrics["K"][str(K)]["steps"][str(K)]
        data[K] = d
    fs = [data[K]["visual"]["l1"] for K in (1, 2, 3)]
    pos = [data[K]["state"]["next_pos_mae"] for K in (1, 2, 3)]
    rot = [data[K]["state"]["next_rot_deg"] for K in (1, 2, 3)]
    prog = [data[K]["progress"]["mae"] for K in (1, 2, 3)]
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.0))
    for ax, y, title, color in zip(
        axes, [fs, pos, rot, prog],
        ["visual L1", "next position MAE", "next orientation error (deg)", "progress MAE"],
        ["#2a6f97", "#2a6f97", "#2a6f97", "#c0392b"],
    ):
        ax.plot((1, 2, 3), y, "o-", color=color, lw=1.4, ms=5)
        ax.set_xticks((1, 2, 3))
        ax.set_xlabel("K (transitions)")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    p = out_dir / "fig_task9_value_error_growth.png"
    fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-prefix", default=str(ROOT / "logs/train_task9_value_seed0"))
    ap.add_argument("--eval-json", default="")
    ap.add_argument("--fig-dir", default=str(ROOT / "docs/创新点"))
    args = ap.parse_args()
    train = read_jsonl(args.log_prefix + "_train.jsonl")
    vals = read_jsonl(args.log_prefix + "_val.jsonl")
    out = Path(args.fig_dir); out.mkdir(parents=True, exist_ok=True)
    best = plot_losses(train, vals, out)
    print("best val step", best)
    if args.eval_json:
        metrics = json.loads(Path(args.eval_json).read_text())
        plot_progress(metrics, out)
        plot_error_growth(metrics, out)
    print("figures saved to", out)


if __name__ == "__main__":
    main()
