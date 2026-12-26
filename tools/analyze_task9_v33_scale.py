#!/usr/bin/env python3
"""Analyze the task9 v3.3 scale-up run (training, G0.5 ranking and MPC)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path("/root/workspace/vla-wm")
RUN = "task9_vjepa_value_v33_scale_seed0"
RUN_DIR = Path("/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale")
SCORE = ROOT / "results/g05_task9_action_scoring"
OUT = ROOT / "docs/创新点"
RES = ROOT / "results/task9_v33_scale"

for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def metric_row(v):
    b = v["branch"]
    return {
        "mean_core": v["mean_core"], "mean_total": v["mean_total"],
        "branch_full": b["match_full"], "branch_mean": b.get("match_mean", 0.0),
        "branch_dev": b["match_dev"], "corr_l1": b["corr_l1"], "opp_l1": b["opp_l1"],
        "rand_l1": b["rand_l1"], "corr_dev": b["corr_dev"], "opp_dev": b["opp_dev"],
        "rand_dev": b["rand_dev"], "state_mae": b["state_mae"],
        "random_k1": v.get("random", {}).get("1", {}).get("latent_l1"),
        "random_k2": v.get("random", {}).get("2", {}).get("latent_l1"),
        "persist_k1": v.get("random", {}).get("1", {}).get("persist_l1"),
        "persist_k2": v.get("random", {}).get("2", {}).get("persist_l1"),
        "action_gate": v.get("action_gate"), "state_gate": v.get("state_gate"),
    }


def training_summary():
    tr = read_jsonl(RUN_DIR / f"{RUN}_train.jsonl")
    va = read_jsonl(RUN_DIR / f"{RUN}_val.jsonl")
    rows = [{"step": r["step"], **metric_row(r["val"])} for r in va]
    best_core = min(rows, key=lambda r: r["mean_core"])
    best_branch = max(rows, key=lambda r: r["branch_full"])
    src_steps = {}
    for s in ("demo", "branch", "random"):
        x = [r for r in tr if r["source"] == s]
        src_steps[s] = {
            "steps": len(x), "mean_step_sec": float(np.mean([r["step_sec"] for r in x])),
            "batch": int(x[0]["batch"]) if x else 0,
        }
    summary = {
        "run": RUN,
        "val_rows": rows,
        "best_core": best_core, "best_branch": best_branch,
        "last": rows[-1],
        "train_steps": len(tr),
        "train_step_sec_sum_h": float(sum(r["step_sec"] for r in tr) / 3600.0),
        "train_step_sec_mean": float(np.mean([r["step_sec"] for r in tr])),
        "peak_mem_gb": float(max(r["peak_mem_gb"] for r in tr)),
        "source_steps": src_steps,
        "config": json.loads((RUN_DIR / f"{RUN}_config.json").read_text()),
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "training_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def score_detail(v):
    """Break down G0.5 ranking accuracy for one checkpoint's scoring JSON."""
    names = ["correct", "opposite", "random"]
    p1 = np.asarray(v["p1"], dtype=np.float64)
    q1 = np.asarray(v["q1"], dtype=np.float64)
    keep = (q1.max(1) - q1.min(1)) > 0.05
    top1 = select_correct = 0
    pair_ok = 0
    pair_n = 0
    pair_types = {}
    true_best_counts = {n: 0 for n in names}
    best_selected = {n: 0 for n in names}
    for i in range(len(q1)):
        if not keep[i]:
            continue
        tb = int(np.argmax(q1[i]))
        pb = int(np.argmax(p1[i]))
        top1 += int(tb == pb)
        select_correct += int(pb == 0)
        true_best_counts[names[tb]] += 1
        best_selected[names[tb]] += int(tb == pb)
        for a in range(3):
            for b in range(a + 1, 3):
                if abs(q1[i, a] - q1[i, b]) < 1e-4:
                    continue
                ok = (q1[i, a] > q1[i, b]) == (p1[i, a] > p1[i, b])
                pair_n += 1
                pair_ok += int(ok)
                key = f"{names[a]}_vs_{names[b]}"
                rec = pair_types.setdefault(key, {"ok": 0, "n": 0})
                rec["ok"] += int(ok)
                rec["n"] += 1
    n = int(keep.sum())
    return {
        "n_points": int(len(q1)), "n_informative": n,
        "top1_n": top1, "top1": top1 / n,
        "select_correct_n": select_correct, "select_correct": select_correct / n,
        "pairwise_n": pair_ok, "pairwise": pair_ok / pair_n, "pairwise_total": pair_n,
        "pairwise_by_type": pair_types,
        "true_best_counts": true_best_counts,
        "best_selected": best_selected,
        "p1_mean": float(p1[keep].mean()), "q1_mean": float(q1[keep].mean()),
        "p1_q1_mae": float(np.abs(p1[keep] - q1[keep]).mean()),
        "p1_min": float(p1[keep].min()), "p1_max": float(p1[keep].max()),
        "q1_min": float(q1[keep].min()), "q1_max": float(q1[keep].max()),
    }


def score_summary():
    steps = {}
    for f in sorted(SCORE.glob("scale_step*_scoring.json")):
        m = re.search(r"scale_step(\d+)_scoring", f.name)
        if not m:
            continue
        d = json.loads(f.read_text())
        v = list(d.values())[0]
        steps[int(m.group(1))] = {
            "top1": v["top1"], "top1_n": v["top1_n"], "pairwise": v["pairwise"],
            "pairwise_n": v["pairwise_n"], "spearman_delta": v["spearman_delta"],
        }
    bests = {}
    best_detail = {}
    p = SCORE / "scale_best_scoring.json"
    if p.exists():
        for name, v in json.loads(p.read_text()).items():
            bests[name] = {
                "top1": v["top1"], "top1_n": v["top1_n"], "pairwise": v["pairwise"],
                "pairwise_n": v["pairwise_n"], "spearman_delta": v["spearman_delta"],
            }
            best_detail[name] = score_detail(v)
    baselines = {}
    for fn, name in [("raw_action_v32_scoring.json", "v32_C2"), ("raw_action_v32_scratch_scoring.json", "v32_scratch")]:
        fp = SCORE / fn
        if fp.exists():
            d = json.loads(fp.read_text())
            baselines[name] = {
                k: {kk: vv[kk] for kk in ("top1", "top1_n", "pairwise", "pairwise_n", "spearman_delta")}
                for k, vv in d.items()
            }
    out = {"by_step": steps, "best": bests, "best_detail": best_detail, "baselines": baselines}
    (SCORE / "v33_scale_scoring_summary.json").write_text(json.dumps(out, indent=2))
    return out


def plot_ranking(out):
    steps = out["by_step"]
    xs = sorted(steps)
    y1 = [steps[x]["top1"] for x in xs]
    y2 = [steps[x]["pairwise"] for x in xs]
    y3 = [steps[x]["spearman_delta"] for x in xs]
    best = out["best"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), dpi=170)
    cols = ["#2563eb", "#0e9384", "#d97706"]
    for ax, ys, title, ylabel in [
        (axes[0], y1, "Top-1 (8 informative points)", "Top-1 rate"),
        (axes[1], y2, "Pairwise (23 pairs)", "Pairwise"),
        (axes[2], y3, "Spearman Δp vs Δqpos", "Spearman"),
    ]:
        ax.plot(xs, ys, marker="o", ms=3, lw=1.3, color="#2563eb", label="v3.3 scale checkpoints")
        ax.set_title(title, fontsize=11); ax.set_xlabel("training step"); ax.set_ylabel(ylabel)
        ax.grid(alpha=.25)
        for name, x, color, marker in [("scale_best_core", 23000, "#dc2626", "*"), ("scale_best_branch", 26000, "#7c3aed", "D")]:
            if name in best:
                ax.scatter([x], [best[name]["top1"] if title.startswith("Top-1") else best[name]["pairwise"] if title.startswith("Pairwise") else best[name]["spearman_delta"]],
                           color=color, marker=marker, s=80, zorder=5, label=f"{name} @ {x//1000}k")
        # baselines from older fixed set
        base_c2 = out["baselines"].get("v32_C2", {}).get("C2_state_delta_ckpt_zeroshot")
        base_sc = out["baselines"].get("v32_scratch", {}).get("scratch_best_core")
        k = "top1" if title.startswith("Top-1") else "pairwise" if title.startswith("Pairwise") else "spearman_delta"
        if base_c2:
            ax.axhline(base_c2[k], ls=":", color="#64748b", lw=1.0, label="C2 (state-δ)")
        if base_sc:
            ax.axhline(base_sc[k], ls="--", color="#94a3b8", lw=1.0, label="v3.2 scratch best_core")
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("task9 v3.3 scale-up: offline G0.5 action ranking over training", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_task9_v33_scale_g05_ranking.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mpc_summary_and_plot():
    methods = {
        "baseline": ("mpc_vs_baseline/baseline_{tid}.json", "G0.5 baseline", "#64748b"),
        "c2": ("mpc_vs_baseline/mpc_{tid}.json", "C2 state-δ MPC", "#2563eb"),
        "raw_ft": ("mpc_raw_finetune/mpc_{tid}.json", "raw fine-tune MPC", "#0e9384"),
        "raw_scratch": ("mpc_raw_scratch/mpc_{tid}.json", "raw from-scratch MPC", "#d97706"),
        "v33_best": ("mpc_v33_scale_best/mpc_{tid}.json", "v3.3 best (23k)", "#dc2626"),
        "v33_step5000": ("mpc_v33_scale_step5000/mpc_{tid}.json", "v3.3 step5k", "#f97316"),
        "v33_best_branch": ("mpc_v33_scale_best_branch/mpc_{tid}.json", "v3.3 best branch (26k)", "#7c3aed"),
        "v33_last": ("mpc_v33_scale_step30000/mpc_{tid}.json", "v3.3 last (30k)", "#be123c"),
    }
    curve_keys = ["baseline", "raw_scratch", "v33_best", "v33_step5000", "v33_last"]
    rows = {}
    for k, (pat, _, _) in methods.items():
        rows[k] = {}
        for tid in (45, 46, 47):
            p = SCORE / pat.format(tid=tid)
            if not p.exists():
                return None
            rows[k][tid] = json.loads(p.read_text())
    summary = {"methods": {}, "tasks": []}
    for k, (_, label, _) in methods.items():
        steps = [rows[k][tid]["steps"] for tid in (45, 46, 47)]
        summary["methods"][k] = {
            "label": label, "steps": steps, "mean_steps": float(np.mean(steps)),
            "success": sum(bool(rows[k][tid]["success"]) for tid in (45, 46, 47)),
        }
    for tid in (45, 46, 47):
        summary["tasks"].append({"task_id": tid, **{k: rows[k][tid]["steps"] for k in methods}})
    (SCORE / "v33_scale_mpc_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.0), dpi=180)
    for j, tid in enumerate((45, 46, 47)):
        ax = axes[j // 2, j % 2]
        for k in curve_keys:
            _, label, color = methods[k]
            q = np.asarray(rows[k][tid]["qpos"])
            ax.plot(np.arange(len(q)), q, color=color, lw=1.7, label=label)
        ax.axhline(0.5, color="#98a2b3", ls=":", lw=1.0)
        ax.set_title(f"task9 init {tid}: stove qpos", fontsize=11)
        ax.set_xlabel("control step", fontsize=9); ax.set_ylabel("qpos", fontsize=9)
        ax.grid(alpha=.18); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
        if j == 0:
            ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax = axes[1, 1]
    keys = list(methods)
    x = np.arange(len(keys)); means = [summary["methods"][k]["mean_steps"] for k in keys]
    bars = ax.bar(x, means, color=[methods[k][2] for k in keys], width=0.6)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["G0.5\nbase", "C2", "raw\nft", "raw\nscratch", "v3.3\nbest", "v3.3\n5k", "v3.3\nbest-b", "v3.3\nlast"], fontsize=7)
    ax.set_ylim(0, 145); ax.set_ylabel("mean control steps", fontsize=9)
    ax.set_title("mean control steps (3 initial states)", fontsize=11)
    ax.grid(axis="y", alpha=.18); ax.set_axisbelow(True)
    fig.suptitle("task9 closed-loop MPC: v3.3 scale vs earlier checkpoints", fontsize=14, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_task9_v33_scale_mpc.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summary


def main():
    train = training_summary()
    score = score_summary()
    plot_ranking(score)
    mpc = mpc_summary_and_plot()
    print("best_core", {k: train["best_core"][k] for k in ("step", "mean_core", "branch_full")})
    print("best_branch", {k: train["best_branch"][k] for k in ("step", "mean_core", "branch_full")})
    print("score best", score["best"])
    if mpc:
        print("mpc", json.dumps(mpc["methods"], indent=2))
    else:
        print("mpc not available yet")


if __name__ == "__main__":
    main()
