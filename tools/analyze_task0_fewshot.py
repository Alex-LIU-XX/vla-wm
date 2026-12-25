#!/usr/bin/env python3
"""Analyze the expanded task9 -> task0 few-shot validation (7 held-out states)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path("/root/workspace/wm_robust_vla")
BASE = ROOT / "results/g05_task0_fewshot"
OUT = ROOT / "docs/创新点/fig_task9_task0_fewshot_expanded.png"
TIDS = [3, 4, 5, 6, 7, 8, 9]
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def load_base():
    out = {}
    for tid in TIDS:
        q = np.load(BASE / "rollouts" / f"0_{tid}" / "rollout.npz")
        meta = json.loads((BASE / "rollouts" / f"0_{tid}" / "meta.json").read_text())
        out[tid] = {"steps": meta["steps"], "success": meta["success"], "qpos": q["qpos"]}
    return out


def load_model(prefix):
    out = {}
    for tid in TIDS:
        d = BASE / prefix
        if not (d / f"mpc_{tid}.json").exists():
            d = BASE / (prefix + "_extra")
        r = json.loads((d / f"mpc_{tid}.json").read_text())
        out[tid] = {"steps": r["steps"], "success": r["success"], "qpos": np.asarray(r["qpos"])}
    return out


def main():
    rows = {
        "baseline": load_base(),
        "base_task9": load_model("mpc_base_model"),
        "fewshot": load_model("mpc_fewshot_model"),
        "fewshot_scratch": load_model("mpc_fewshot_scratch_model"),
        "fewshot_yuheng": load_model("mpc_fewshot_yuheng_model"),
    }
    labels = {"baseline": "G0.5 baseline", "base_task9": "task9 raw\n(zero-shot)",
              "fewshot": "C2-chain\n(qpos label)",
              "fewshot_scratch": "raw scratch\n(qpos label)",
              "fewshot_yuheng": "raw scratch\n(Yuheng label)"}
    colors = {"baseline": "#64748b", "base_task9": "#2563eb", "fewshot": "#0e9384",
              "fewshot_scratch": "#7c3aed", "fewshot_yuheng": "#d97706"}

    out = {"methods": {}, "tasks": []}
    for k, rs in rows.items():
        steps = [rs[t]["steps"] for t in TIDS]
        out["methods"][k] = {"steps": steps, "mean_steps": float(np.mean(steps)),
                             "success": sum(bool(rs[t]["success"]) for t in TIDS)}
    for tid in TIDS:
        out["tasks"].append({"task_id": tid, **{k: rows[k][tid]["steps"] for k in rows}})
    (BASE / "fewshot_summary_expanded.json").write_text(json.dumps(out, indent=2))

    fig = plt.figure(figsize=(14.5, 8.4), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
    ax = fig.add_subplot(gs[0, 0:2])
    x = np.arange(len(TIDS)); w = 0.8 / len(rows)
    for j, k in enumerate(rows):
        vals = out["methods"][k]["steps"]
        ax.bar(x + (j - 1) * w, vals, w, color=colors[k], label=labels[k].replace("\n", " "))
    ax.set_xticks(x); ax.set_xticklabels([str(t) for t in TIDS])
    ax.set_ylabel("成功所需控制步", fontsize=9); ax.set_xlabel("held-out 初始状态", fontsize=9)
    ax.set_title("7 个 held-out 状态的控制步（全部成功）", fontsize=11)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    ax = fig.add_subplot(gs[0, 2])
    means = [out["methods"][k]["mean_steps"] for k in rows]
    bars = ax.bar(range(len(rows)), means, color=[colors[k] for k in rows], width=0.6)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([labels[k].replace("\n", "\n") for k in rows], fontsize=7.2)
    ax.set_ylabel("平均控制步", fontsize=9); ax.set_ylim(0, 160)
    ax.set_title("7 个状态平均", fontsize=11)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    for j, tid in enumerate([3, 6, 9]):
        ax = fig.add_subplot(gs[1, j])
        for k in rows:
            q = -np.asarray(rows[k][tid]["qpos"])
            ax.plot(np.arange(len(q)), q, color=colors[k], lw=1.8, label=labels[k].replace("\n", " "))
        ax.axhline(0.145, color="#98a2b3", ls=":", lw=1.0)
        ax.set_title(f"初始状态 {tid}: 抽屉开度", fontsize=11)
        ax.set_xlabel("控制步", fontsize=9); ax.set_ylabel("−qpos (rad)", fontsize=9)
        ax.grid(alpha=0.18); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
        if j == 0:
            ax.legend(fontsize=6.8, frameon=False, loc="upper left")

    fig.suptitle("跨任务 few-shot 扩展验证：qpos-derived 与 Yuheng dense progress 对照",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
