"""Figures for the V-JEPA 2.1 and AR/FM addendum (Section 9)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 160})

# --- V-JEPA state probe and 0.5 s action ablation ---
fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.6))
labels = ["DINOv2\nimage", "V-JEPA\nimage", "DINOv2\nclip mean", "V-JEPA\nclip"]
actual = [0.1411, 0.1148, -0.1025, 0.2169]
zero = [0.1623, 0.1249, -0.1298, 0.1795]
x = np.arange(len(labels))
w = 0.36
ax = axs[0]
ax.bar(x - w / 2, actual, w, label="actual action", color="#4c72b0")
ax.bar(x + w / 2, zero, w, label="zero action", color="#c44e52")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Delta R² vs persistence")
ax.set_title("0.5 s action-conditioned latent prediction")
for i, (a, z) in enumerate(zip(actual, zero)):
    ax.text(i - w / 2, a + (0.012 if a >= 0 else -0.035), f"{a:+.3f}", ha="center", fontsize=8)
    ax.text(i + w / 2, z + (0.012 if z >= 0 else -0.035), f"{z:+.3f}", ha="center", fontsize=8)
ax.set_ylim(-0.2, 0.28)
ax.legend(frameon=False, fontsize=8, loc="upper left")

ax = axs[1]
names = ["DINOv2\nimage", "V-JEPA\nimage", "DINOv2\nspatial", "V-JEPA\nspatial", "V-JEPA\nclip"]
vals = [0.7156, 0.8631, 0.7450, 0.8174, 0.7984]
bars = ax.bar(names, vals, color=["#8c8c8c", "#55a868", "#8c8c8c", "#55a868", "#4c72b0"])
ax.set_ylim(0, 1.0)
ax.set_ylabel("linear-probe R² (state)")
ax.set_title("In-domain state probe (held-out episodes)")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
ax.axhline(0.7156, color="#8c8c8c", ls="--", lw=0.8)
fig.tight_layout()
fig.savefig("/root/workspace/wm_robust_vla/results/figures/fig6_vjepa.png")
plt.close(fig)

# --- AR vs FM held-out 17 ---
conds = ["Base 20k", "+1 demo", "+1 demo\n+ recovery"]
ar = [13, 13, 17]
fm5 = [14, 9, 16]
fm6 = [14, 15, 17]
x = np.arange(3)
w = 0.26
fig, ax = plt.subplots(figsize=(8.6, 3.5))
ax.bar(x - w, ar, w, label="AR (lr 1e-5)", color="#4c72b0")
ax.bar(x, fm5, w, label="FM (lr 1e-5)", color="#dd8452")
ax.bar(x + w, fm6, w, label="FM (lr 1e-6)", color="#55a868")
ax.set_xticks(x)
ax.set_xticklabels(conds)
ax.set_ylim(0, 18.6)
ax.set_ylabel("Successes / 17")
ax.set_title("Held-out 17 robot-initial tasks: AR vs FM")
for i, (a, b, c) in enumerate(zip(ar, fm5, fm6)):
    for off, v in [(-w, a), (0, b), (w, c)]:
        ax.text(i + off, v + 0.25, str(v), ha="center", fontsize=9)
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("/root/workspace/wm_robust_vla/results/figures/fig7_ar_fm.png")
plt.close(fig)
print("saved figs 6 and 7")
