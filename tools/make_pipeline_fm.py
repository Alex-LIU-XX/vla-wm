import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.size':11,'figure.dpi':160})
fig,ax=plt.subplots(figsize=(12.8,5.6)); ax.set_xlim(0,12.8); ax.set_ylim(0,5.6); ax.axis('off')
def box(x,y,w,h,text,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=0.14',fc=fc,ec='#555555',lw=1.0))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10.0,linespacing=1.35)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,lw=1.1,color='#555555'))
# phase labels
ax.text(0.15,5.2,'Phase 1: generate recovery data (state WM + MPC)',fontsize=11,color='#1f3f5f',weight='bold')
ax.text(0.15,2.45,'Phase 2: train FM VLA (LeRobot → full-parameter SFT → validation)',fontsize=11,color='#1f3f5f',weight='bold')
# top row
box(0.15,3.35,2.75,1.35,'1 nominal demo +\n20 training-task initial states\n+ N(0,0.06) joint noise','#dbe8f6')
box(3.15,3.35,2.55,1.35,'State WM (7D)\n48,058 transitions\nval MSE 8.9e-4','#fff2cc')
box(5.95,3.35,2.55,1.35,'WM MPC controller\nH=3, demo prior\nrecover → track','#d9ead3')
box(8.75,3.35,3.55,1.35,'39 recovery episodes\n21 random + 18 coverage\n18/20 training tasks','#ead1dc')
arrow(2.90,4.02,3.10,4.02); arrow(5.70,4.02,5.90,4.02); arrow(8.50,4.02,8.70,4.02)
# bottom row
box(0.15,0.85,3.35,1.35,'LeRobot packaging\n40 dirs · 3,497 samples\n1 demo + 39 recovery','#fce5cd')
box(3.95,0.85,3.35,1.35,'FM VLA 2B\nfull-parameter SFT\n1000 steps, lr 1e-6','#f4cccc')
box(7.75,0.85,3.35,1.35,'Validation\nheld-out 17 · all 37\ncross-axis 35 · unseen 132','#d0e0e3')
arrow(3.50,1.52,3.90,1.52); arrow(7.30,1.52,7.70,1.52)
ax.text(0.15,0.35,'Stage 0: state WM excludes target task 9.  Stage 1: perturb 20 training tasks.  Stage 2: WM MPC recovery.  Stage 3: FM full SFT.  Stage 4: multi-split evaluation.',fontsize=8.6,color='#333333')
fig.tight_layout(); fig.savefig('/root/workspace/wm_robust_vla/results/figures/fig_pipeline_fm.png'); plt.close(fig)
