"""Plot the action-chunk horizon study."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
SUMMARY = ROOT / "results" / "chunk_study_summary.json"
OUT = ROOT / "results" / "figures" / "fig_chunk_size.png"

data = json.loads(SUMMARY.read_text())
hs = sorted(int(k) for k in data)
sec = [h * 0.25 for h in hs]
direct_top = [data[str(h)]["direct_test"]["rank_top1"] for h in hs]
ar_top = [data[str(h)].get("ar_test", {}).get("rank_top1", np.nan) for h in hs]
direct_dr2 = [data[str(h)]["direct_test"]["deltaR2"] for h in hs]
ar_dr2 = [data[str(h)].get("ar_test", {}).get("deltaR2", np.nan) for h in hs]
pixel = [data[str(h)]["direct_test"]["pixel_mae"] for h in hs]
persist = [data[str(h)]["direct_test"]["persist"] for h in hs]
x = np.arange(len(hs))

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180})
fig, axs = plt.subplots(1, 3, figsize=(14.8, 3.7))

ax = axs[0]
ax.plot(x, direct_top, marker="o", lw=2, color="#4c72b0", label="direct block -> z(t+H)")
ax.plot(x, ar_top, marker="s", lw=2, color="#b36b39", label="one-step AR rollout (H≤8)")
ax.axhline(0.125, color="k", ls=":", lw=1)
ax.text(0.02, 0.145, "chance", ha="left", fontsize=8, color="k")
ax.set_xticks(x); ax.set_xticklabels([f"{s:.2f}s\nH={h}" for s, h in zip(sec, hs)])
ax.set_ylim(0, 1.02); ax.set_ylabel("true-action top-1")
ax.set_title("Action ranking (8 candidates)")
ax.legend(frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(0.0, 0.95))

ax = axs[1]
ax.plot(x, direct_dr2, marker="o", lw=2, color="#4c72b0", label="direct block -> z(t+H)")
ax.plot(x, ar_dr2, marker="s", lw=2, color="#b36b39", label="one-step AR rollout (H≤8)")
ax.axhline(0, color="k", ls=":", lw=1)
ax.set_xticks(x); ax.set_xticklabels([f"{s:.2f}s\nH={h}" for s, h in zip(sec, hs)])
ax.set_ylim(0, 0.45); ax.set_ylabel("Delta R² vs persistence")
ax.set_title("Latent future prediction")
ax.legend(frameon=False, fontsize=7.8, loc="upper right")

ax = axs[2]
bars = ax.bar(x, pixel, color="#8fb3d9", width=0.65, label="pixel MAE (0-255)")
ax.set_xticks(x); ax.set_xticklabels([f"{s:.2f}s\nH={h}" for s, h in zip(sec, hs)])
ax.set_ylabel("pixel MAE")
ax.set_ylim(0, 5.0)
ax.set_title("Visual change over the block")
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.plot(x, persist, marker="o", lw=1.8, color="#7a3e8f", label="latent change (persistence MSE)")
ax2.set_ylabel("latent change", color="#7a3e8f")
ax2.tick_params(axis="y", colors="#7a3e8f")
for b, v in zip(bars, pixel):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", fontsize=7.5)



fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
