#!/usr/bin/env python3
"""Draw the task-9 structured-latent VJEPA-AR value model schematic."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("/root/workspace/wm_robust_vla/docs/创新点/fig_task9_value_architecture.png")


def box(ax, x, y, w, h, text, fc="#eef3f9", ec="#8fa9c2", fs=8.2, weight="normal"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                       linewidth=0.9, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="#1f2d3a", weight=weight, linespacing=1.25, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#4d5d6b", ls="-", rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=9, linewidth=lw, color=color,
                                linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(12.4, 6.7))
    ax.set_xlim(0, 125)
    ax.set_ylim(0, 68)
    ax.axis("off")

    # ---------- panel (a) ----------
    ax.text(1, 65.0, "(a) Encode image + proprioception into a structured latent and score it",
            fontsize=10.2, weight="bold", color="#173b56")
    box(ax, 1, 51, 15, 8, "image $o_t$\n256 x 256", fc="#f4f6f8")
    box(ax, 19, 51, 22, 8, "V-JEPA 2-AC ViT-g\nfrozen, 1.012B", fc="#eaf1fb", ec="#9bb7d4")
    box(ax, 44, 51, 15, 8, "$v_t$\n256 x 1408")
    box(ax, 1, 40, 15, 8, "proprio $s_t$\n7D", fc="#f4f6f8")
    box(ax, 19, 40, 22, 8, "$E_s$ (official)\n7 -> 1024", fc="#eaf1fb", ec="#9bb7d4")
    box(ax, 44, 40, 15, 8, "$u_t$\n1024")
    box(ax, 63, 44, 20, 11, "$z_t=(v_t,u_t)$\nstructured latent", fc="#edf4ec", ec="#9fc3a8")
    box(ax, 86, 44, 18, 11, "$V_\\phi$\nmean+max pool\n3840 -> 1", fc="#f3eaf8", ec="#b9a0cc")
    box(ax, 107, 46, 13, 6, "$p_0$", fc="#ffffff")

    for x1, x2 in ((16, 19), (41, 44)):
        arrow(ax, x1, 55, x2, 55)
        arrow(ax, x1, 44, x2, 44)
    arrow(ax, 59, 55, 63, 51, rad=-0.15)
    arrow(ax, 59, 44, 63, 48, rad=0.15)
    arrow(ax, 83, 49.5, 86, 49.5)
    arrow(ax, 104, 49.5, 107, 49.5)
    ax.text(62.5, 38.2, "current-latent value; the same head is reused after every transition",
            fontsize=8.2, color="#5d6b78")

    # ---------- panel (b) ----------
    ax.text(1, 33.0, "(b) Action-conditioned transition; repeat K = 1, 2, 3 times using predicted state",
            fontsize=10.2, weight="bold", color="#173b56")
    box(ax, 1, 18, 16, 8, "$z_t=(v_t,u_t)$")
    box(ax, 1, 4, 16, 8, "action block\n$L=10..32$", fc="#fff3e0", ec="#d9b282")
    box(ax, 21, 4, 18, 8, "$A_L$\ncausal action-block\nencoder (1.86M)", fc="#fff3e0", ec="#d9b282")
    box(ax, 43, 4, 12, 8, "$a_t$\n1024", fc="#fff3e0", ec="#d9b282")
    box(ax, 59, 17, 22, 11, "VJEPA-AR predictor\n305.22M, official init", fc="#e8f3ea", ec="#9fc3a8")
    box(ax, 85, 17, 17, 11, "$v_{t+L}$\n256 x 1408", fc="#edf4ec", ec="#9fc3a8")
    box(ax, 59, 3, 22, 8, "$\\Delta s$ head (1.18M)\n$(u_t,a_t)\\to\\Delta s$", fc="#fff3e0", ec="#d9b282")
    box(ax, 85, 3, 17, 8, "integrate $s_t+\\Delta s$\n$\\to s_{t+L}$\n$\\to E_s\\to u_{t+L}$", fc="#edf4ec", ec="#9fc3a8")
    box(ax, 106, 14, 16, 11, "$z_{t+L}$\n$=(v_{t+L},u_{t+L})$", fc="#edf4ec", ec="#9fc3a8")
    box(ax, 106, 2, 16, 8, "$V_\\phi$ (shared)\n$\\to p_{t+L}$", fc="#f3eaf8", ec="#b9a0cc")

    arrow(ax, 17, 8, 21, 8)
    arrow(ax, 39, 8, 43, 8)
    arrow(ax, 55, 8, 59, 21, rad=-0.12)
    arrow(ax, 55, 8, 59, 7, rad=0.05)
    arrow(ax, 17, 22, 59, 23, rad=0.16)
    arrow(ax, 81, 22.5, 85, 22.5)
    arrow(ax, 81, 7, 85, 7)
    arrow(ax, 102, 18, 106, 17, rad=-0.12)
    arrow(ax, 102, 7, 106, 16, rad=-0.15)
    arrow(ax, 114, 14, 114, 10)

    # explicit loop label
    ax.text(1.5, 0.2, "loop K = 1..3: use predicted $v_{t+L}, s_{t+L}$ (no teacher forcing); "
                      "each step contributes a reward $r_k=p_k-p_{k-1}$",
            fontsize=8.0, color="#5d6b78")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
