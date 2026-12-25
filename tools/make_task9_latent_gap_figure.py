#!/usr/bin/env python3
"""Static example of the latent-gap visualization used in the HTML viewer."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")


def main():
    d = json.loads((ROOT / "results/task9_value_v2_viewer/data.json").read_text())
    L = "24"; ep_id = 428; step = 30
    vis = [i for i in range(len(d["frame_episode"])) if d["frame_episode"][i] == ep_id and d["frame_index"][i] == step]
    if not vis:
        raise SystemExit("frame not found")
    vi = vis[0]
    q = np.frombuffer(base64.b64decode(d["latent_test"]["maps"][L][vi]), dtype=np.uint8).reshape(4, 256)
    vals = d["latent_test"]["values"][L][vi]
    fig = plt.figure(figsize=(11.6, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.12)
    for k, (name, arr) in enumerate(zip(d["latent_test"]["variants"], q)):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(arr.reshape(16, 16), cmap="Blues", vmin=0, vmax=255)
        ax.set_title(f"{name}  L1={vals[k]:.3f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    cax = fig.add_axes([0.92, 0.62, 0.012, 0.22])
    fig.colorbar(im, cax=cax, ticks=[0, 255])
    cax.set_yticklabels(["0", f"{d['latent_test']['scale'][L][vi]:.2f}"], fontsize=8)
    cax.set_ylabel("token L1", fontsize=8)
    # gap curves for L=24 on episode 428
    ax = fig.add_subplot(gs[1, :])
    ids = [i for i in range(len(d["frame_episode"])) if d["frame_episode"][i] == ep_id]
    es = [d["frame_index"][i] for i in ids]
    colors = {"current": "#7f8c8d", "correct": "#059669", "opposite": "#dc2626", "random": "#d97706"}
    ls = {"current": "--", "correct": "-", "opposite": "-", "random": "-"}
    for k, name in enumerate(d["latent_test"]["variants"]):
        y = [d["latent_test"]["values"][L][i][k] for i in ids]
        ax.plot(es, y, ls=ls[name], lw=1.4, color=colors[name], label=name)
    ax.axvline(step, color="#111827", lw=0.9, ls=":")
    ax.annotate(f"s={step} → s+L={step+24}", (step, ax.get_ylim()[1]), xytext=(4, -10),
                textcoords="offset points", fontsize=8, color="#344054")
    ax.set_xlabel("current / start frame s"); ax.set_ylabel("L1 to true s+L visual latent")
    ax.set_title("latent gap vs start frame (L=24, val episode 428)", fontsize=11)
    ax.grid(alpha=0.2); ax.legend(fontsize=8, frameon=False, ncol=4, loc="lower right")
    fig.suptitle("Latent gap visualization: current latent and action-conditioned next-latent predictions", fontsize=12)
    out = ROOT / "docs/创新点/fig_task9_latent_gap_example.png"
    fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
