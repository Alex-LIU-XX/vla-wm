#!/usr/bin/env python3
"""Compare G0.5 action-interface variants (oracle delta, raw, adapters)."""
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
OUT = ROOT / "docs/创新点/fig_task9_g05_action_interface.png"
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]; break
plt.rcParams["axes.unicode_minus"] = False


def main():
    oracle = json.loads((BASE / "summary.json").read_text())["models"]
    raw = json.loads((BASE / "raw_action_scoring_results.json").read_text())
    adapter = json.loads((BASE / "adapter_scoring_results.json").read_text())
    loo = json.loads((BASE / "loo_adapter_scoring_results.json").read_text())["models"]
    rows = {}
    for m, key in [("A", "A"), ("C2", "C2_last")]:
        rows[m] = {
            "oracle": oracle[key]["informative"],
            "raw": raw[m],
            "demo_adapter": adapter[m],
            "g05_loo_adapter": loo[m],
        }
    out = {"C2": rows["C2"], "C2_vs_raw": {
        "oracle": rows["C2"]["oracle"],
        "raw": rows["C2"]["raw"],
    }, "A": rows["A"]}
    (BASE / "action_interface_summary.json").write_text(json.dumps(out, indent=2))
    # C2 bars
    labels = ["oracle\nstate-delta", "raw\nG0.5 action", "demo\ndelta adapter", "G0.5 LOO\ndelta adapter"]
    keys = ["oracle", "raw", "demo_adapter", "g05_loo_adapter"]
    # raw/adapter top1 keys differ; handle
    t1 = [rows["C2"]["oracle"]["top1_true_best"], rows["C2"]["raw"]["top1"], rows["C2"]["demo_adapter"]["top1"], rows["C2"]["g05_loo_adapter"]["top1"]]
    pw = [rows["C2"]["oracle"]["pairwise"], rows["C2"]["raw"]["pairwise"], rows["C2"]["demo_adapter"]["pairwise"], rows["C2"]["g05_loo_adapter"]["pairwise"]]
    rho = [rows["C2"]["oracle"]["spearman_delta"], rows["C2"]["raw"]["spearman_delta"], rows["C2"]["demo_adapter"]["spearman_delta"], rows["C2"]["g05_loo_adapter"]["spearman_delta"]]
    x = np.arange(len(labels)); w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    ax.bar(x - w / 2, t1, w, color="#2563eb", label="Top-1 true-best")
    ax.bar(x + w / 2, pw, w, color="#0e9384", label="Pairwise")
    ax.axhline(1 / 3, ls="--", lw=0.9, color="#98a2b3")
    ax.axhline(0.5, ls=":", lw=0.9, color="#98a2b3")
    for i, (a, b) in enumerate(zip(t1, pw)):
        ax.text(i - w / 2, a + 0.025, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, b + 0.025, f"{b:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("评分", fontsize=9); ax.set_title("C2：动作排序能力（8 个有信息分支点）", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
    ax = axes[1]
    bars = ax.bar(labels, rho, color=["#2563eb", "#0e9384", "#d97706", "#b45309"], width=0.6)
    for b, v in zip(bars, rho):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color="#d0d5dd", lw=0.8)
    ax.set_ylim(-0.05, 0.78); ax.set_ylabel("Spearman Δp", fontsize=9); ax.set_title("C2：Δp 与 Δqpos 的秩相关", fontsize=11)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
    fig.suptitle("G0.5 动作接口实验：raw action 直接输入 vs oracle state-delta vs 学习到的 adapter", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout(); fig.savefig(OUT, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("wrote", OUT)
    for m in ("A", "C2"):
        print(m, json.dumps({k: {kk: (vv if kk != "top1_true_best" else vv) for kk, vv in v.items() if kk in ("top1", "top1_true_best", "pairwise", "spearman_delta")} for k, v in rows[m].items()}, indent=2))


if __name__ == "__main__":
    main()
