import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(11.2, 5.2))
ax.axis('off')

def box(x, y, w, h, title, sub='', fc='#e8f0f8', ec='#42556a', fs=10.5, sfs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.035',
                 facecolor=fc, edgecolor=ec, lw=1.0))
    if sub:
        ax.text(x+w/2, y+0.62*h, title, ha='center', va='center', fontsize=fs, fontweight='bold')
        ax.text(x+w/2, y+0.27*h, sub, ha='center', va='center', fontsize=sfs, color='#333333')
    else:
        ax.text(x+w/2, y+h/2, title, ha='center', va='center', fontsize=fs, fontweight='bold')

def arrow(x1, y1, x2, y2, color='#555555', lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', color=color, lw=lw,
                 mutation_scale=12, connectionstyle=f'arc3,rad={rad}'))

ax.text(0.5, 0.95, 'Offline: learn an action-conditioned latent world model', ha='center', fontsize=13, fontweight='bold')
box(0.02, 0.66, 0.21, 0.20, 'Offline robot videos', '433 episodes · 2 cameras · 4 fps', '#eaf2fb')
box(0.27, 0.66, 0.22, 0.20, 'V-JEPA 2-AC encoder', 'frozen ViT-g, 1408-d latents', '#eaf2fb')
box(0.52, 0.66, 0.23, 0.20, 'ACLD predictor', 'action-contrastive · ensemble', '#dcefe2')
box(0.78, 0.66, 0.20, 0.20, 'Latent rollouts', 'H = 1–8 · main H=6', '#dcefe2')
arrow(0.23, 0.76, 0.27, 0.76)
arrow(0.49, 0.76, 0.52, 0.76)
arrow(0.75, 0.76, 0.78, 0.76)

ax.text(0.5, 0.50, 'Online loop: improve the VLA without new simulator calls', ha='center', fontsize=13, fontweight='bold')
box(0.02, 0.22, 0.21, 0.20, 'AR VLA  πθ', 'one demo + offline states', '#fdf0df')
box(0.27, 0.22, 0.18, 0.20, 'K action chunks', 'candidate proposals', '#fdf0df')
box(0.49, 0.22, 0.21, 0.20, 'Latent rollout', 'WM predicts z(t+H)', '#dcefe2')
box(0.74, 0.22, 0.24, 0.20, 'CCLV verifier', 'progress + uncertainty + prior', '#efe3f4')
arrow(0.23, 0.32, 0.27, 0.32)
arrow(0.45, 0.32, 0.49, 0.32)
arrow(0.70, 0.32, 0.74, 0.32)
arrow(0.86, 0.42, 0.86, 0.49)
arrow(0.86, 0.49, 0.13, 0.49)
arrow(0.13, 0.49, 0.13, 0.42)
ax.text(0.50, 0.575, 'top-k selection  ->  SFT / trust-region self-distillation', ha='center', fontsize=9.5, color='#1f3f5f')

ax.text(0.02, 0.08, 'Policy prior: AR action log-prob / entropy', fontsize=8.8, color='#555555')
ax.text(0.50, 0.08, 'Reward gate: uncertainty-calibrated CCLV', fontsize=8.8, color='#555555')
ax.text(0.86, 0.08, 'No new simulator rollouts', fontsize=8.8, color='#a33a3a', ha='center', fontweight='bold')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig('docs/创新点/fig_plan.png', dpi=200, bbox_inches='tight')
print('saved docs/创新点/fig_plan.png')
