#!/usr/bin/env python3
"""Summarize and plot the G0.5 action-scoring pilot."""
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
OUT = ROOT / "docs/创新点/fig_task9_g05_action_scoring.png"
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def top1(true, pred):
    return float(np.argmax(pred) == np.argmax(true))


def pairwise(true, pred):
    ok = n = 0
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            if abs(true[i] - true[j]) < 1e-4:
                continue
            n += 1
            if (true[i] > true[j]) == (pred[i] > pred[j]):
                ok += 1
    return ok, n


def metrics(p1, p0, q1, q0, keep):
    t = [top1(q1[i], p1[i]) for i in range(len(p1)) if keep[i]]
    pw = [pairwise(q1[i], p1[i]) for i in range(len(p1)) if keep[i]]
    ok = sum(a for a, _ in pw); n = sum(b for _, b in pw)
    rho = float(spearmanr((p1[keep] - p0[keep]).reshape(-1), (q1[keep] - q0[keep].reshape(-1, 1)).reshape(-1)).correlation)
    rho_abs = float(spearmanr(p1[keep].reshape(-1), q1[keep].reshape(-1)).correlation)
    return {"top1_true_best": float(np.mean(t)), "pairwise": float(ok / n), "spearman_delta": rho, "spearman_abs": rho_abs}


def main():
    r = json.loads((BASE / "scoring_results.json").read_text())
    meta = json.loads((BASE / "branches/meta.json").read_text())
    pts = [(meta["branches"][i]["task_id"], meta["branches"][i]["branch_step"])
           for i in range(0, len(meta["branches"]), 3)]
    q = np.asarray(r["models"]["C2_last"]["q1"])
    spread = q.max(1) - q.min(1)
    keep = spread > 0.05
    summary = {"points": pts, "qpos_spread": spread.tolist(), "informative": keep.tolist(), "models": {}}
    for name, m in r["models"].items():
        p1 = np.asarray(m["p1"]); p0 = np.asarray(m["p0"])
        q1 = np.asarray(m["q1"]); q0 = np.asarray(m["q0"])
        summary["models"][name] = {
            "all": metrics(p1, p0, q1, q0, np.ones(len(p1), bool)),
            "informative": metrics(p1, p0, q1, q0, keep),
            "p1": p1.tolist(), "p0": p0.tolist(),
            "top1_correct_all": float(np.mean([float(np.argmax(p1[i]) == 0) for i in range(len(p1))])),
            "top1_correct_informative": float(np.mean([float(np.argmax(p1[i]) == 0) for i in range(len(p1)) if keep[i]])),
        }
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2))
    m = r["models"]["C2_last"]
    p1 = np.asarray(m["p1"]); p0 = np.asarray(m["p0"])
    q1 = np.asarray(m["q1"]); q0 = np.asarray(m["q0"])
    dp = (p1 - p0)[keep].reshape(-1); dq = (q1 - q0[:, None])[keep].reshape(-1)

    names = ["A", "C2_last", "C4_last", "C6_last"]
    labels = ["A", "C2", "C4", "C6"]
    colors = ["#98a2b3", "#2563eb", "#16a34a", "#b45309"]
    top1v = [summary["models"][n]["informative"]["top1_true_best"] for n in names]
    pwv = [summary["models"][n]["informative"]["pairwise"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=180, gridspec_kw={"width_ratios": [0.9, 0.9, 1.35]})
    ax = axes[0]
    bars = ax.bar(labels, top1v, color=colors, width=0.62)
    ax.axhline(1 / 3, ls="--", lw=1, color="#667085", label="随机 1/3")
    ax.set_ylim(0, 1); ax.set_ylabel("Top-1 正确率", fontsize=9)
    ax.set_title("A. 选出真实最优动作", fontsize=11)
    for b, v in zip(bars, top1v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    ax = axes[1]
    bars = ax.bar(labels, pwv, color=colors, width=0.62)
    ax.axhline(0.5, ls="--", lw=1, color="#667085", label="随机 0.5")
    ax.set_ylim(0, 1); ax.set_ylabel("Pairwise 正确率", fontsize=9)
    ax.set_title("B. 三个候选动作两两排序", fontsize=11)
    for b, v in zip(bars, pwv):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    ax = axes[2]
    cols = {"correct": "#2563eb", "opposite": "#dc2626", "random": "#d97706"}
    labels_v = {"correct": "correct", "opposite": "opposite", "random": "random"}
    pv = np.asarray(m["p1"]); pv0 = np.asarray(m["p0"])
    for k, v in enumerate(["correct", "opposite", "random"]):
        ax.scatter((pv[keep] - pv0[keep])[:, k], (q1[keep] - q0[keep][:, None])[:, k],
                   s=38, color=cols[v], label=labels_v[v], alpha=0.85, edgecolors="white", linewidths=0.5)
    rho = summary["models"]["C2_last"]["informative"]["spearman_delta"]
    ax.set_xlabel("预测 Δp（世界模型，10 步）", fontsize=9)
    ax.set_ylabel("真实 Δqpos（炉灶 knob，10 步）", fontsize=9)
    ax.set_title(f"C. C2 的预测动作效应（Spearman={rho:.2f}）", fontsize=11)
    ax.axhline(0, color="#d0d5dd", lw=0.8); ax.axvline(0, color="#d0d5dd", lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.18)

    fig.suptitle("G0.5 动作打分实验：世界模型给 G0.5 分支动作排序（8 个有真实差异的分支点）",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)
    print(json.dumps({n: summary["models"][n]["informative"] for n in names}, indent=2))


if __name__ == "__main__":
    main()
