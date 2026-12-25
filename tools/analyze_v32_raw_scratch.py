#!/usr/bin/env python3
"""Analyze the raw-action-from-scratch task9 model."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path("/root/workspace/wm_robust_vla")
BASE = ROOT / "results/g05_task9_action_scoring"
OUT_RANK = ROOT / "docs/创新点/fig_task9_v32_raw_scratch_ranking.png"
OUT_MPC = ROOT / "docs/创新点/fig_task9_v32_raw_scratch_mpc.png"
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def main():
    rank = json.loads((BASE / "raw_action_v32_scoring.json").read_text())
    scratch = json.loads((BASE / "raw_action_v32_scratch_scoring.json").read_text())
    keys = ["C2_state_delta_ckpt_zeroshot", "v32_raw_best_branch", "scratch_best_branch"]
    labels = ["C2\n(state-δ ckpt,\nraw eval)", "v3.2 raw\nfine-tune", "v3.2 raw\nfrom scratch"]
    colors = ["#2563eb", "#0e9384", "#d97706"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.2), dpi=180)
    ax = axes[0]
    x = np.arange(len(keys)); w = 0.35
    t1 = [rank[k]["top1"] if k in rank else scratch[k]["top1"] for k in keys]
    pw = [rank[k]["pairwise"] if k in rank else scratch[k]["pairwise"] for k in keys]
    b1 = ax.bar(x - w / 2, t1, w, color="#2563eb", label="Top-1 true-best")
    b2 = ax.bar(x + w / 2, pw, w, color="#0e9384", label="Pairwise")
    for b, v in zip(b1, t1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, pw):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(1 / 3, ls="--", lw=0.9, color="#98a2b3")
    ax.axhline(0.5, ls=":", lw=0.9, color="#98a2b3")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("correct rate", fontsize=9)
    ax.set_title("G0.5 raw-action ranking", fontsize=11)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    ax = axes[1]
    rho = [rank[k]["spearman_delta"] if k in rank else scratch[k]["spearman_delta"] for k in keys]
    bars = ax.bar(x, rho, color=colors, width=0.6)
    for b, v in zip(bars, rho):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.75); ax.set_ylabel("Spearman Δp vs Δqpos", fontsize=9)
    ax.set_title("Global action-effect rank correlation", fontsize=11)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
    fig.suptitle("从零 raw-action 训练：粗排序保持，Spearman 略低于 C2，高于 raw 微调",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout(); fig.savefig(OUT_RANK, bbox_inches="tight", facecolor="white"); plt.close(fig)

    runs = {
        "baseline": ("mpc_vs_baseline/baseline_{tid}.json", "G0.5 baseline", "#64748b"),
        "c2": ("mpc_vs_baseline/mpc_{tid}.json", "C2 state-δ MPC", "#2563eb"),
        "raw_ft": ("mpc_raw_finetune/mpc_{tid}.json", "raw fine-tune MPC", "#0e9384"),
        "raw_scratch": ("mpc_raw_scratch/mpc_{tid}.json", "raw from-scratch MPC", "#d97706"),
    }
    rows = {}
    for k, (pat, _, _) in runs.items():
        rows[k] = {}
        for tid in (45, 46, 47):
            rows[k][tid] = json.loads((BASE / pat.format(tid=tid)).read_text())

    summary = {"methods": {}, "tasks": []}
    for k, (_, label, _) in runs.items():
        steps = [rows[k][tid]["steps"] for tid in (45, 46, 47)]
        summary["methods"][k] = {"label": label, "steps": steps, "mean_steps": float(np.mean(steps)),
                                 "success": sum(bool(rows[k][tid]["success"]) for tid in (45, 46, 47))}
    for tid in (45, 46, 47):
        summary["tasks"].append({"task_id": tid, **{k: rows[k][tid]["steps"] for k in runs}})
    (BASE / "raw_scratch_mpc_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.0), dpi=180)
    for j, tid in enumerate((45, 46, 47)):
        ax = axes[j // 2, j % 2]
        for k, (_, label, color) in runs.items():
            q = np.asarray(rows[k][tid]["qpos"])
            ax.plot(np.arange(len(q)), q, color=color, lw=1.8, label=label)
        ax.axhline(0.5, color="#98a2b3", ls=":", lw=1.0)
        ax.set_title(f"task9 初始状态 {tid}：炉灶 qpos", fontsize=11)
        ax.set_xlabel("控制步", fontsize=9); ax.set_ylabel("qpos", fontsize=9)
        ax.grid(alpha=0.18); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
        if j == 0:
            ax.legend(fontsize=7.0, frameon=False, loc="upper left")
    ax = axes[1, 1]
    x = np.arange(4); means = [summary["methods"][k]["mean_steps"] for k in runs]
    bars = ax.bar(x, means, color=[runs[k][2] for k in runs], width=0.6)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["G0.5\nbaseline", "C2 state-δ\nMPC", "raw\nfine-tune", "raw\nfrom scratch"], fontsize=8)
    ax.set_ylim(0, 145); ax.set_ylabel("平均控制步", fontsize=9)
    ax.set_title("平均控制步（3 个初始状态）", fontsize=11)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
    fig.suptitle("task9 闭环 MPC：raw-from-scratch vs C2 vs baseline", fontsize=14, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_MPC, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("wrote", OUT_RANK, OUT_MPC)
    print(json.dumps(summary["methods"], indent=2))


if __name__ == "__main__":
    main()
