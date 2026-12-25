#!/usr/bin/env python3
"""Analyze the closed-loop G0.5 task9 MPC pilot and its fixed-candidate controls."""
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
DIRS = {
    "baseline": BASE / "mpc_vs_baseline",
    "mpc": BASE / "mpc_vs_baseline",
    "fixed2": BASE / "mpc_vs_baseline_fixed2",
    "fixed4": BASE / "mpc_vs_baseline_fixed4",
}
TIDS = [45, 46, 47]
COLORS = {"baseline": "#64748b", "mpc": "#2563eb", "fixed2": "#d97706", "fixed4": "#0e9384"}
LABELS = {
    "baseline": "G0.5 baseline",
    "mpc": "C2 MPC",
    "fixed2": "固定候选 2（xyz×1.15）",
    "fixed4": "固定候选 4（rot×1.15）",
}
LS = {"baseline": "-", "mpc": "-", "fixed2": "--", "fixed4": "-."}
OUT = ROOT / "docs/创新点/fig_task9_g05_mpc.png"

for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def load(method: str, tid: int) -> dict:
    stem = "fixed" if method.startswith("fixed") else method
    return json.loads((DIRS[method] / f"{stem}_{tid}.json").read_text())


def main():
    data = {m: {} for m in DIRS}
    for m in DIRS:
        for tid in TIDS:
            data[m][tid] = load(m, tid)

    # fixed4 was collected in separate invocations; write a combined summary.
    fixed4_summary = [
        {k: data["fixed4"][tid][k] for k in ("task_id", "mode", "success", "steps", "qpos_end", "qpos_max")}
        for tid in TIDS
    ]
    (DIRS["fixed4"] / "fixed4_summary.json").write_text(json.dumps(fixed4_summary, indent=2))
    (DIRS["fixed4"] / "fixed_summary.json").write_text(json.dumps(fixed4_summary, indent=2))

    summary = {"setup": {
        "task": "LIBERO-Goal task7 turn_on_the_stove (base LIBERO)",
        "init_ids": TIDS,
        "max_steps": 300,
        "sim_env": "GalaxeaVLA venv: robosuite 1.4.0 / MuJoCo 3.3.2",
        "mpc_world_model": "C2 task9 v3.1 (cf_dev_seed0_last), raw G0.5 action chunks",
        "candidates": ["0 original", "1 xyz×0.85", "2 xyz×1.15", "3 rot×0.85", "4 rot×1.15"],
    }, "methods": {}, "tasks": [], "mpc_choices": {}}
    for m in DIRS:
        steps = [data[m][tid]["steps"] for tid in TIDS]
        summary["methods"][m] = {
            "success": sum(bool(data[m][tid]["success"]) for tid in TIDS),
            "steps": steps,
            "mean_steps": float(np.mean(steps)),
            "mean_qpos_end": float(np.mean([data[m][tid]["qpos_end"] for tid in TIDS])),
        }
    for tid in TIDS:
        row = {"task_id": tid}
        for m in DIRS:
            row[m] = {k: data[m][tid][k] for k in ("success", "steps", "qpos_end", "qpos_max")}
        row["delta_steps_mpc"] = data["mpc"][tid]["steps"] - data["baseline"][tid]["steps"]
        row["delta_steps_fixed2"] = data["fixed2"][tid]["steps"] - data["baseline"][tid]["steps"]
        row["delta_steps_fixed4"] = data["fixed4"][tid]["steps"] - data["baseline"][tid]["steps"]
        summary["tasks"].append(row)
        choices = data["mpc"][tid]["choices"]
        summary["mpc_choices"][str(tid)] = {str(c): int(choices.count(c)) for c in sorted(set(choices))}

    (BASE / "mpc_analysis_summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------- figure: 2×3 ----------------
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), dpi=180)
    for ax, tid in zip(axes[0], TIDS):
        for m in DIRS:
            q = np.asarray(data[m][tid]["qpos"])
            ax.plot(np.arange(len(q)), q, color=COLORS[m], ls=LS[m], lw=1.8, label=LABELS[m])
        ax.axhline(0.5, color="#98a2b3", ls=":", lw=1.0)
        ax.set_title(f"初始状态 {tid}：炉灶旋钮 qpos", fontsize=11)
        ax.set_xlabel("控制步", fontsize=9)
        ax.set_ylabel("qpos", fontsize=9)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    axes[0][0].legend(fontsize=7.2, frameon=False, loc="upper left")

    ax = axes[1][0]
    x = np.arange(len(TIDS)); w = 0.2
    for j, m in enumerate(DIRS):
        vals = [data[m][tid]["steps"] for tid in TIDS]
        b = ax.bar(x + (j - 1.5) * w, vals, w, color=COLORS[m], label=LABELS[m])
        for bb, v in zip(b, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 2, str(v), ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x); ax.set_xticklabels([str(t) for t in TIDS])
    ax.set_ylim(0, 185); ax.set_ylabel("成功所需控制步", fontsize=9)
    ax.set_title("每个初始状态的控制步（全部成功）", fontsize=11)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True); ax.tick_params(labelsize=8)

    ax = axes[1][1]
    means = [summary["methods"][m]["mean_steps"] for m in DIRS]
    bars = ax.bar(list(DIRS), means, color=[COLORS[m] for m in DIRS], width=0.62, label=list(DIRS))
    for b, v, m in zip(bars, means, DIRS):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        for tid in TIDS:
            ax.scatter([b.get_x() + b.get_width() / 2], [data[m][tid]["steps"]],
                       color="white", edgecolor="#1f2937", s=18, zorder=3, linewidth=0.6)
    ax.set_xticks(range(len(DIRS)))
    ax.set_xticklabels(["baseline", "C2 MPC", "fixed\nxyz×1.15", "fixed\nrot×1.15"], fontsize=8)
    ax.set_ylim(0, 185); ax.set_ylabel("平均控制步", fontsize=9)
    ax.set_title("平均控制步（点是 3 个初始状态）", fontsize=11)
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    ax = axes[1][2]
    c2 = [summary["mpc_choices"][str(t)].get("2", 0) for t in TIDS]
    c4 = [summary["mpc_choices"][str(t)].get("4", 0) for t in TIDS]
    ax.bar([str(t) for t in TIDS], c2, color="#2563eb", label="候选 2（xyz×1.15）")
    ax.bar([str(t) for t in TIDS], c4, bottom=c2, color="#d97706", label="候选 4（rot×1.15）")
    for i, (a, b) in enumerate(zip(c2, c4)):
        ax.text(i, a + b + 0.2, f"{a}+{b}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 16); ax.set_ylabel("决策次数", fontsize=9)
    ax.set_title("C2 在 MPC 中选择的候选", fontsize=11)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)

    fig.suptitle("G0.5 task9 闭环 MPC：世界模型打分 vs G0.5 baseline vs 固定候选对照",
                 fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------------- figure: per-decision C2 process score curves ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.1), dpi=180, sharey=False)
    cand_colors = ["#94a3b8", "#cbd5e1", "#2563eb", "#fbbf24", "#d97706"]
    cand_names = ["0 原动作", "1 xyz×0.85", "2 xyz×1.15", "3 rot×0.85", "4 rot×1.15"]
    for ax, tid in zip(axes, TIDS):
        rows = data["mpc"][tid]["scores"]
        steps = [r["step"] for r in rows]
        for c in range(5):
            y = [r["scores"][c] for r in rows]
            ax.plot(steps, y, color=cand_colors[c], lw=1.7 if c in (2, 4) else 0.9,
                    alpha=1.0 if c in (2, 4) else 0.55, label=cand_names[c])
        chosen_x = [r["step"] for r in rows]
        chosen_y = [r["scores"][r["choice"]] for r in rows]
        ax.scatter(chosen_x, chosen_y, marker="*", s=55, color="#111827", zorder=5, label="被选中")
        ax.set_title(f"初始状态 {tid}：C2 预测 p_next", fontsize=11)
        ax.set_xlabel("决策步（每 10 步重规划）", fontsize=9)
        ax.set_ylabel("C2 value_next", fontsize=9)
        ax.grid(alpha=0.18); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=6.6, frameon=False, ncol=2, loc="upper left")
    fig.suptitle("G0.5 task9 MPC 过程分数曲线：大部分决策中候选 2 领先，候选 4 只在后半段反超",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    score_out = ROOT / "docs/创新点/fig_task9_g05_mpc_scores.png"
    fig.savefig(score_out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", score_out)

    print("wrote", OUT)
    print(json.dumps(summary["methods"], indent=2))
    print("fixed4", [(t, data["fixed4"][t]["steps"]) for t in TIDS])


if __name__ == "__main__":
    main()
