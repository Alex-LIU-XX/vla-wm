import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(12.4, 6.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

def box(x, y, w, h, title, sub="", fc="#eaf2fb", ec="#3f5872", ts=10.0, ss=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                facecolor=fc, edgecolor=ec, lw=1.1))
    if sub:
        ax.text(x+w/2, y+h*0.66, title, ha="center", va="center", fontsize=ts, fontweight="bold", color="#13263a")
        ax.text(x+w/2, y+h*0.29, sub, ha="center", va="center", fontsize=ss, color="#33404e", linespacing=1.25)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color="#13263a")

def arrow(x1, y1, x2, y2, rad=0.0, color="#42566b", lw=1.5, dash=False):
    ls = (0, (3, 3)) if dash else "-"
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))

# panel labels
ax.text(1.5, 58.0, "(a) Train a reward-aware joint latent world model on one source distribution", fontsize=11.5,
        fontweight="bold", color="#173654")
ax.text(1.5, 28.4, "(b) Use it for receding-horizon scoring and latent-space policy optimization", fontsize=11.5,
        fontweight="bold", color="#173654")

# top
box(2, 45, 17.5, 9.5, "LIBERO-Goal only", "433 ep · 52,895 frames · 20 Hz\n10 tasks; dense labels today: task 9\n(911 frames at 4 fps)")
box(22, 45, 17.2, 9.5, "Frozen encoder", "V-JEPA 2-AC ViT-g\n256 tokens per view × 1408-d\nvision weights frozen")
box(42, 45, 19.2, 9.5, "JWM-R predictor", "z_t + s_t + action chunk\nchunk length L ~ U[10, 32]\nL is exact on the 20 Hz clock")
box(64, 45, 14.0, 9.5, "Future latent", "ẑ_{t+L}\n(same V-JEPA space)")
box(81.5, 45, 16.5, 9.5, "Reward heads", "r̂ / p̂ / ŝ / σ\nfuture-latent only")
arrow(19.5, 49.7, 22, 49.7); arrow(39.2, 49.7, 42, 49.7)
arrow(61.2, 49.7, 64, 49.7); arrow(78, 49.7, 81.5, 49.7)

box(42, 33.5, 19.2, 7.2, "Action chunk encoder", "raw 7-D actions + duration\nvariable-length transformer / GRU", fc="#fdf0df")
arrow(51.6, 40.7, 51.6, 45, color="#9b6a35")
box(64, 31.0, 34.0, 9.2, "", fc="#e8f3ea")
ax.text(81, 37.5, "Training objective (encoder frozen)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#13263a")
ax.text(81, 34.7, "L = L_dyn + λ_r L_reward + λ_c L_cons + λ_u L_unc", ha="center", va="center", fontsize=8.2, color="#13263a")
ax.text(81, 32.1, "real future + imagined future  ·  progress delta  ·  stop-grad ablation",
        ha="center", va="center", fontsize=7.0, color="#33404e")
arrow(82, 45, 82, 40.2, color="#4f7a5c", dash=True)

# bottom
box(2, 14.5, 19.5, 9.8, "G0.5 AR policy", "latent bridge: z_t + s_t + language\nimage-only → image+latent → latent-only", fc="#fdf0df")
box(24.5, 14.5, 15.8, 9.8, "K candidates", "sample 32-step chunks\nsame state, same length")
box(43, 14.5, 18.6, 9.8, "JWM-R rollout", "predict ẑ_{t+L}, p̂, ŝ, σ\nL = 10…32, no new simulator")
box(64.5, 14.5, 17.0, 9.8, "Dense score", "Δp̂ + λ_s ŝ − β σ\nuncertainty-gated", fc="#e8f3ea")
box(84.0, 14.5, 14.0, 9.8, "MPC / GRPO", "top-1 execution\nor group-normalized update", fc="#efe3f4")
arrow(21.5, 19.4, 24.5, 19.4); arrow(40.3, 19.4, 43, 19.4)
arrow(61.6, 19.4, 64.5, 19.4); arrow(81.5, 19.4, 84, 19.4)
# feedback loop
arrow(91, 14.5, 91, 8.8, color="#6b4d82"); arrow(91, 8.8, 12, 8.8, color="#6b4d82")
arrow(12, 8.8, 12, 14.5, color="#6b4d82")
ax.text(51, 10.7, "policy update: SFT first, then GRPO (PPO as ablation), KL to reference, replay",
        ha="center", va="center", fontsize=7.7, color="#5a3f6d")

box(28, 1.8, 37, 5.0, "Evaluation only", "Goal: in-distribution  ·  Object: WM/reward cross-suite  ·  no Object training", fc="#f7f7f7", ts=8.8, ss=7.0)
arrow(88, 14.5, 70, 6.8, color="#777777", dash=True, rad=-0.15)

fig.tight_layout()
fig.savefig("/root/workspace/wm_robust_vla/docs/创新点/fig_jwm_r_plan.png", dpi=220, bbox_inches="tight")
print("saved")
