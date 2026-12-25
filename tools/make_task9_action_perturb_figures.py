#!/usr/bin/env python3
"""Figures for the Task 9 v2 action-perturbation test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(Path("/root/workspace/wm_robust_vla/results/task9_value_v2_viewer/action_perturbation.json")))
    ap.add_argument("--out-dir", default=str(Path("/root/workspace/wm_robust_vla/docs/创新点")))
    args = ap.parse_args()
    d = json.loads(Path(args.json).read_text())["per_l"]
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    Ls = sorted(int(k) for k in d)
    colors = {"correct": "#2a6f97", "opposite": "#c0392b", "random": "#d68910"}
    for key, ylabel, title, fname in [
        ("p1_mae", "p1 MAE vs true progress", "Action perturbation: p1 score error", "fig_task9_action_perturb_p1_mae.png"),
        ("visual_l1", "visual latent L1 vs true future", "Action perturbation: visual latent error", "fig_task9_action_perturb_visual_l1.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.4, 3.6))
        for v in ("correct", "opposite", "random"):
            y = [d[str(L)]["variants"][v][key] for L in Ls]
            ax.plot(Ls, y, "o-", ms=3.4, lw=1.4, color=colors[v], label=v)
        if key == "visual_l1":
            y = [d[str(L)]["variants"]["correct"]["visual_persist_l1"] for L in Ls]
            ax.plot(Ls, y, "--", lw=1.1, color="#7f8c8d", label="persistence")
        ax.axvspan(10, 32, color="#2a6f97", alpha=0.06)
        ax.axvline(8, color="#c0392b", lw=0.9, ls=":")
        ax.text(8.3, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.90,
                "L=8 (OOD)", color="#c0392b", fontsize=8)
        ax.set_xlabel("action block length L"); ax.set_ylabel(ylabel)
        ax.set_title(title + " (K=1)")
        ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(out / fname, dpi=160, bbox_inches="tight"); plt.close(fig)
    print("saved to", out)


if __name__ == "__main__":
    main()
