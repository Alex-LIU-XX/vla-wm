import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(11,4.0)); ax.axis('off')
def box(x,y,w,h,t,c):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.03',fc=c,ec='#555555',lw=1.2))
 ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10)
def arrow(a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.5,color='#333333'))
box(0.02,0.62,0.19,0.24,'1 nominal demo\n(80 frames)','#d9e8f5')
box(0.26,0.62,0.20,0.24,'State world model\n7D EE+gripper','#f5e6cc')
box(0.51,0.62,0.24,0.24,'WM MPC recovery\nstate tracking','#d9f0d9')
box(0.80,0.62,0.17,0.24,'18 recovery\nepisodes','#e8d9f5')
box(0.04,0.10,0.26,0.24,'20 train task initial states\n+ N(0,0.06) joint noise','#eeeeee')
box(0.39,0.10,0.27,0.24,'G0.5 AR 2B fine-tune\n500 steps / 1,607 samples','#f5d6d6')
box(0.80,0.10,0.17,0.24,'Held-out eval\n17 tasks','#dddddd')
arrow((0.21,0.74),(0.26,0.74)); arrow((0.46,0.74),(0.51,0.74)); arrow((0.75,0.74),(0.80,0.74))
arrow((0.17,0.34),(0.60,0.62))  # train states -> MPC
arrow((0.885,0.62),(0.58,0.34))  # recovery episodes -> G0.5
arrow((0.11,0.62),(0.44,0.34))   # demo -> G0.5
arrow((0.66,0.22),(0.80,0.22))   # G0.5 -> eval
ax.text(0.40,0.48,'1 demo + 18 recovery episodes',ha='center',fontsize=9,style='italic')
ax.text(0.32,0.53,'perturbation source',ha='center',fontsize=9,style='italic')
ax.set_xlim(0,1); ax.set_ylim(0,1); fig.tight_layout(); fig.savefig('/root/workspace/wm_robust_vla/results/figures/fig0_pipeline.png',dpi=200,bbox_inches='tight')
