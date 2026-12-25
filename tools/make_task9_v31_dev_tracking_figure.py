#!/usr/bin/env python3
"""Compare branch-dev tracking runs (C2..C6)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31")
OUT = Path("/root/workspace/wm_robust_vla/docs/创新点")
RUNS = [
    ("task9_vjepa_value_v31_cf_dev_seed0", "C2 dev-weight"),
    ("task9_vjepa_value_v31_cf_adapter_seed0", "C3 scalar adapter"),
    ("task9_vjepa_value_v31_cf_channel_seed0", "C4 channel adapter"),
    ("task9_vjepa_value_v31_cf_centered_dev_seed0", "C6 centered dev-only"),
]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), dpi=160)
    for run, label in RUNS:
        p = D / f"{run}_val.jsonl"
        if not p.exists():
            continue
        rs = [json.loads(l) for l in open(p)]
        steps = [r["step"] for r in rs]
        axes[0].plot(steps, [r["val"]["branch"]["match_full"] for r in rs], marker="o", ms=3, label=label)
        axes[1].plot(steps, [r["val"]["branch"]["match_dev"] for r in rs], marker="o", ms=3, label=label)
    axes[0].set_title("branch full target match"); axes[1].set_title("branch token-dev target match")
    axes[1].axhline(1/3, ls="--", c="gray", lw=1)
    for ax in axes:
        ax.set_xlabel("fine-tune step"); ax.grid(alpha=.25); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_task9_v31_dev_tracking.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote dev tracking figure")


if __name__ == "__main__":
    main()
