#!/usr/bin/env python3
"""Explanatory figure for branch-dev matching on task 9 v3.1."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = Path("/root/workspace/wm_robust_vla")
RES = ROOT / "results/task9_value_v31"
OUT = ROOT / "docs/创新点/fig_task9_v31_branch_dev_explained.png"

# Chinese labels: prefer an installed CJK font.
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def load(tag):
    return json.loads((RES / f"branch_{tag}.json").read_text())["overall"]


def panel_decomposition(ax):
    """Schematic: z = mean + dev (values are illustrative)."""
    rng = np.random.default_rng(7)
    T, D = 14, 28
    global_v = np.linspace(-1.1, 1.1, D) + 0.35 * np.sin(np.linspace(0, 3 * np.pi, D))
    local = 0.55 * np.sin(np.arange(T)[:, None] * 0.85 + np.arange(D)[None, :] * 0.55)
    local += 0.15 * rng.normal(size=(T, D))
    z = 0.8 * global_v[None, :] + local
    m = z.mean(axis=0)
    dev = z - m
    sep = np.full((2, D), np.nan)
    comp = np.ma.masked_invalid(np.vstack([z, sep, np.tile(m, (T, 1)), sep, dev]))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    ax.imshow(comp, aspect="auto", cmap=cmap, interpolation="nearest")
    ys = [(T - 1) / 2, T + 2 + (T - 1) / 2, 2 * T + 4 + (T - 1) / 2]
    ax.set_yticks(ys)
    ax.set_yticklabels(["z\n完整 latent", "mean(z)\n整体趋势", "dev(z)\n细节残差"], fontsize=9)
    ax.set_xticks([])
    ax.set_ylabel("")
    ax.set_xlabel("latent 维度（示意，实际 256 tokens × 1024 dims）", fontsize=9)
    ax.set_title("A. branch dev 比较的是哪一部分？", fontsize=12, pad=10)
    ax.text(0.015, 0.965, "z = mean(z) + dev(z)", transform=ax.transAxes, ha="left", va="top",
            fontsize=11, color="#182230",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d0d5dd", alpha=0.92))


def panel_matrix(ax, c6):
    D = np.asarray(c6["matrix_dev"], float)
    labels = ["正确\ncorrect", "反向\nopposite", "随机\nrandom"]
    im = ax.imshow(D, cmap="YlOrRd", vmin=0.027, vmax=0.060)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("真实动作对应的未来", fontsize=9)
    ax.set_ylabel("模型预测的动作分支", fontsize=9, labelpad=16)
    ax.set_title("B. 只用 dev 做“三选一”：C6 平均距离矩阵\n（蓝框 = 每行最小距离）", fontsize=11.5, pad=9)
    for i in range(3):
        j = int(np.argmin(D[i]))
        for c in range(3):
            color = "white" if D[i, c] > 0.047 else "#182230"
            ax.text(c, i, f"{D[i, c]:.4f}", ha="center", va="center", fontsize=9.5, color=color)
        ax.add_patch(Rectangle((j - 0.49, i - 0.49), 0.98, 0.98, fill=False, lw=2.4, ec="#1d4ed8"))
    ax.set_xlabel("真实动作对应的未来\n平均矩阵上三行都更接近 correct；实际 match 逐个 triplet 统计，C6 = 0.365", fontsize=8.5)


def panel_c6(ax, c6):
    vals = [c6["match_full"], c6["match_mean"], c6["match_dev"]]
    names = ["branch full\n完整 latent", "branch mean\n整体趋势", "branch dev\n局部细节"]
    colors = ["#2563eb", "#0e9384", "#d97706"]
    bars = ax.bar(names, vals, color=colors, width=0.62)
    ax.axhline(1 / 3, ls="--", lw=1, color="#98a2b3")
    ax.set_ylim(0.25, 1.08)
    ax.set_ylabel("匹配准确率（越高越好）", fontsize=9)
    ax.set_title("C. C6：整体未来很准，局部细节很差（虚线 = 随机 1/3）", fontsize=12, pad=10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#182230")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def panel_models(ax):
    tags = ["cf", "cfdev", "cfadapter", "cfchannel", "cfcentered"]
    labels = ["C\n基线", "C2\ndev 加权", "C3\nscalar", "C4\nchannel", "C6\ncentered"]
    vals = [load(t)["match_dev"] for t in tags]
    colors = ["#98a2b3", "#d97706", "#7c3aed", "#16a34a", "#b45309"]
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.axhline(1 / 3, ls="--", lw=1, color="#98a2b3")
    ax.set_ylim(0.30, 0.39)
    ax.set_ylabel("branch dev 匹配率（越高越好）", fontsize=9)
    ax.set_title("D. branch dev：只比蒙对高一点点", fontsize=12, pad=10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9, color="#182230")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.96, "C2 的 dev 绝对误差下降了，但 dev match 几乎不动：\n"
                        "误差变小 ≠ 三个动作能被区分开。",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="#475467",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#eaecf0", alpha=0.95))


def main():
    c6 = load("cfcentered")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4), dpi=180)
    panel_decomposition(axes[0, 0])
    panel_matrix(axes[0, 1], c6)
    panel_c6(axes[1, 0], c6)
    panel_models(axes[1, 1])
    fig.suptitle("branch dev 图解：测的是“去掉整体趋势后，动作对应的细节能不能选对”",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0.015, 1, 0.955), h_pad=4.0, w_pad=2.0)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
