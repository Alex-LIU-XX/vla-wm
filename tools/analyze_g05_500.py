#!/usr/bin/env python3
"""Summarize the expanded 500-point G0.5 ranking evaluation."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/vla-wm")
SCORE = ROOT / "results/g05_task9_action_scoring"
OUT = ROOT / "docs/创新点"
BASE = "scale500_best_scoring.json"
FILES = {
    "v33_best": "scale500_best_scoring.json",
    "c2_raw": "scale500_c2_raw_scoring.json",
    "v32_scratch": "scale500_v32_scratch_best_scoring.json",
    "v33_last": "scale500_last_scoring.json",
}
LABELS = {
    "v33_best": "v3.3 best (23k)",
    "c2_raw": "C2 raw direct",
    "v32_scratch": "v3.2 raw-scratch",
    "v33_last": "v3.3 last (30k)",
}
C_NAMES = ["correct", "opposite", "random"]


def load(name):
    path = SCORE / FILES[name]
    d = list(json.loads(path.read_text()).values())[0]
    return d, np.asarray(d["q1"]), np.asarray(d["p1"]), np.asarray(d["q0"]), np.asarray(d["p0"])


def pairwise_stats(q1, p1, idxs):
    ok = n = 0
    by_type = {}
    for i in idxs:
        for a in range(3):
            for b in range(a + 1, 3):
                if abs(q1[i, a] - q1[i, b]) < 1e-4:
                    continue
                n += 1
                good = (q1[i, a] > q1[i, b]) == (p1[i, a] > p1[i, b])
                ok += int(good)
                key = f"{C_NAMES[a]}_vs_{C_NAMES[b]}"
                rec = by_type.setdefault(key, {"ok": 0, "n": 0})
                rec["ok"] += int(good); rec["n"] += 1
    return ok, n, by_type


def metrics(q1, p1, q0, p0, idxs):
    idxs = np.asarray(idxs)
    choose = np.argmax(p1[idxs], axis=1)
    true = np.argmax(q1[idxs], axis=1)
    top1 = float(np.mean(choose == true))
    select_correct = float(np.mean(choose == 0))
    always_correct = float(np.mean(true == 0))
    ok, n, by_type = pairwise_stats(q1, p1, idxs)
    rho = float(spearmanr((p1[idxs] - p0[idxs]).reshape(-1),
                          (q1[idxs] - q0[idxs]).reshape(-1)).correlation)
    return {
        "n": int(len(idxs)), "top1": top1, "top1_n": f"{int(np.sum(choose == true))}/{len(idxs)}",
        "pairwise": ok / n, "pairwise_n": f"{ok}/{n}",
        "spearman_delta": rho, "select_correct": select_correct,
        "select_correct_n": f"{int(np.sum(choose == 0))}/{len(idxs)}",
        "always_correct_top1": always_correct,
        "pairwise_by_type": by_type,
    }


def cluster_ci(q1, p1, q0, p0, by, seed=0, reps=2000):
    ids = list(by)
    rng = np.random.default_rng(seed)
    top, pw, rho, sel, base = [], [], [], [], []
    for _ in range(reps):
        chosen = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([np.asarray(by[t]) for t in chosen])
        m = metrics(q1, p1, q0, p0, idx)
        top.append(m["top1"]); pw.append(m["pairwise"]); rho.append(m["spearman_delta"])
        sel.append(m["select_correct"]); base.append(m["always_correct_top1"])
    return {
        "n_rollouts": len(ids), "reps": reps,
        "top1_ci": np.percentile(top, [2.5, 97.5]).tolist(),
        "pairwise_ci": np.percentile(pw, [2.5, 97.5]).tolist(),
        "spearman_ci": np.percentile(rho, [2.5, 97.5]).tolist(),
        "select_correct_ci": np.percentile(sel, [2.5, 97.5]).tolist(),
        "always_correct_top1_ci": np.percentile(base, [2.5, 97.5]).tolist(),
    }


def plot(summary):
    models = ["v33_best", "c2_raw", "v32_scratch", "v33_last"]
    labels = [LABELS[m] for m in models]
    top = [summary["models"][m]["top1"] for m in models]
    pw = [summary["models"][m]["pairwise"] for m in models]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=180)

    x = np.arange(len(models))
    axes[0].bar(x - 0.18, top, width=0.36, label="Top-1", color="#2563eb")
    axes[0].bar(x + 0.18, pw, width=0.36, label="Pairwise", color="#0e9384")
    axes[0].axhline(summary["always_correct_top1"], color="#dc2626", ls="--", lw=1.2,
                    label=f"always correct Top-1 = {summary['always_correct_top1']:.1%}")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.0); axes[0].set_title("Top-1 / Pairwise (500 points)")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    axes[0].grid(axis="y", alpha=.2)

    pt = summary["models"]["v33_best"]["pairwise_by_type"]
    keys = ["correct_vs_opposite", "correct_vs_random", "opposite_vs_random"]
    vals = [pt[k]["ok"] / pt[k]["n"] for k in keys]
    axes[1].bar(range(3), vals, color=["#2563eb", "#d97706", "#7c3aed"])
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(["correct\nvs opposite", "correct\nvs random", "opposite\nvs random"], fontsize=8)
    axes[1].set_ylim(0, 1.0); axes[1].set_title("v3.3 best: pairwise by pair type")
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=8)
    axes[1].grid(axis="y", alpha=.2)

    cm = np.asarray(summary["confusion"])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks(range(3)); axes[2].set_yticks(range(3))
    axes[2].set_xticklabels(C_NAMES); axes[2].set_yticklabels(C_NAMES)
    axes[2].set_xlabel("predicted best"); axes[2].set_ylabel("true best")
    axes[2].set_title("v3.3 best: Top-1 confusion")
    for i in range(3):
        for j in range(3):
            axes[2].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=9)
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle("G0.5 task9 expanded offline ranking: 500 informative branch points / 24 rollouts",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_task9_g05_500_summary.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    meta = json.loads((SCORE / "branches_500/meta.json").read_text())
    points = meta["points"]
    by = defaultdict(list)
    for i, p in enumerate(points):
        by[int(p["task_id"])].append(i)

    models = {}
    for name in FILES:
        d, q1, p1, q0, p0 = load(name)
        m = metrics(q1, p1, q0, p0, np.arange(len(q1)))
        m["checkpoint"] = d["checkpoint"]
        m["n_informative"] = d["n_informative"]
        models[name] = m

    best, q1, p1, q0, p0 = load("v33_best")
    has = np.argmax(p1, axis=1)
    true = np.argmax(q1, axis=1)
    conf = np.zeros((3, 3), int)
    for t, h in zip(true, has):
        conf[t, h] += 1
    old3 = np.concatenate([np.asarray(by[t]) for t in (577, 578, 580)])
    rest = np.array([i for i in range(len(q1)) if int(points[i]["task_id"]) not in (577, 578, 580)])

    _, _, c2_p1, _, c2_p0 = load("c2_raw")
    # paired McNemar for Top-1
    a_ok = has == true
    c2_ok = np.argmax(c2_p1, axis=1) == true
    n10 = int(np.sum(a_ok & ~c2_ok)); n01 = int(np.sum(~a_ok & c2_ok))
    from scipy.stats import binomtest
    summary = {
        "n_points": len(q1), "n_rollouts": len(by),
        "n_candidates": 683, "n_candidate_informative": 542,
        "sampling": "24 successful G0.5 rollouts; correct 10-step qpos delta>0.02 (and extra 0.005-0.02); final qpos range>0.05; 500 of 542 informative random seed 0",
        "true_best_counts": {C_NAMES[i]: int(np.sum(true == i)) for i in range(3)},
        "always_correct_top1": float(np.mean(true == 0)),
        "confusion": conf.tolist(),
        "models": models,
        "cluster_ci": cluster_ci(q1, p1, q0, p0, by),
        "subsets": {
            "old3_rollouts": metrics(q1, p1, q0, p0, old3),
            "other21_rollouts": metrics(q1, p1, q0, p0, rest),
        },
        "mcNemar_top1_vs_c2": {"v33_only": n10, "c2_only": n01,
                               "p_value": float(binomtest(n10, n10 + n01, 0.5).pvalue)},
        "calibration": {"p1_mean": float(p1.mean()), "q1_mean": float(q1.mean()),
                        "p1_q1_mae": float(np.abs(p1 - q1).mean())},
    }
    (SCORE / "scale500_summary.json").write_text(json.dumps(summary, indent=2))
    plot(summary)
    print(json.dumps({m: {k: models[m][k] for k in ("top1_n", "top1", "pairwise_n", "pairwise", "spearman_delta", "select_correct_n")} for m in models}, indent=2))
    print("always_correct_top1", summary["always_correct_top1"])
    print("cluster_ci", json.dumps(summary["cluster_ci"], indent=2))
    print("wrote", SCORE / "scale500_summary.json", OUT / "fig_task9_g05_500_summary.png")


if __name__ == "__main__":
    main()
