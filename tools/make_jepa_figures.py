import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); OUT=Path('/root/workspace/wm_robust_vla/results/figures'); OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180})
zero=json.load(open(D/'eval_zeroshot_rank.json')); one=json.load(open(D/'eval_onedemo_euler_rank.json')); allt=json.load(open(D/'eval_alltarget_euler_rank.json'))
# fig 1
fig,axs=plt.subplots(1,2,figsize=(9.2,3.5))
hs=[1,2,3,4]
for ax,key,title,chance in [(axs[0],'deltaR2','Latent rollout: target held-out',0.0),(axs[1],'rank_top1','Action-chunk ranking: target held-out',0.125)]:
    for name,data,color,style in [('Zero-shot',zero,'#8c8c8c','--'),('One-demo fine-tune',one,'#4c72b0','-'),('All-target fine-tune',allt,'#55a868','-')]:
        vals=[]
        for h in hs:
            d=data['target'].get(str(h)); vals.append(d[key] if d else np.nan)
        ax.plot(hs,vals,marker='o',color=color,linestyle=style,label=name,lw=1.8)
    if chance:
        ax.axhline(chance,color='k',ls=':',lw=1)
        ax.text(3.9,chance+0.02,'chance',ha='right',fontsize=8,color='k')
    ax.set_xticks(hs); ax.set_xlabel('latent rollout horizon (4 fps steps)'); ax.set_title(title)
axs[0].set_ylabel('Delta R² vs persistence'); axs[1].set_ylabel('true action top-1')
axs[0].legend(frameon=False,fontsize=7.5,loc='lower right')
fig.tight_layout(); fig.savefig(OUT/'fig_jepa_wm.png'); plt.close(fig)
# fig 2 reward gate
goal=json.load(open(D/'goal_ranking_metrics.json')); lp=json.load(open(D/'latent_planner_metrics.json')); rew=json.load(open(D/'reward_head_metrics.json'))
fig,axs=plt.subplots(1,2,figsize=(9.2,3.5))
x=np.arange(3); w=0.26
vals_err=[allt['target'][str(h)]['rank_top1'] for h in [1,2,4]]
vals_goal=[goal[str(h)]['goal_demo_top1'] for h in [1,2,4]]
vals_phase=[lp[str(h)]['rank_top1'] for h in [1,2,4]]
axs[0].bar(x-w,vals_err,w,label='latent future error',color='#55a868')
axs[0].bar(x,vals_goal,w,label='goal latent distance',color='#4c72b0')
axs[0].bar(x+w,vals_phase,w,label='learned progress head',color='#dd8452')
axs[0].axhline(0.125,color='k',ls=':',lw=1); axs[0].text(2.35,0.14,'chance',fontsize=8,ha='right')
axs[0].set_xticks(x); axs[0].set_xticklabels(['h=1','h=2','h=4']); axs[0].set_ylim(0,1.0); axs[0].set_ylabel('true-action top-1')
axs[0].set_title('Can the score rank the true action?'); axs[0].legend(frameon=False,fontsize=7.5)
# success head AUC
real_auc=rew['eval_range']['auc']; imag=[lp[str(h)]['success_auc'] for h in [1,2,4]]
bars=axs[1].bar(['real frames','wm h=1','wm h=2','wm h=4'],[real_auc]+imag,color=['#55a868','#4c72b0','#4c72b0','#4c72b0'])
axs[1].set_ylim(0,1.05); axs[1].set_ylabel('success-head AUC'); axs[1].set_title('Success head on real vs imagined latents')
for b,v in zip(bars,[real_auc]+imag): axs[1].text(b.get_x()+b.get_width()/2,v+0.02,f'{v:.2f}',ha='center',fontsize=8)
fig.tight_layout(); fig.savefig(OUT/'fig_jepa_gate.png'); plt.close(fig)
# fig 3 pipeline diagram
fig,ax=plt.subplots(figsize=(10,4.0)); ax.axis('off')
def box(x,y,w,h,text,fc):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.03',fc=fc,ec='#4a4a4a',lw=0.8)
    ax.add_patch(p); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8.5,wrap=True)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=10,lw=1,color='#555'))
# top: WM training
box(0.02,0.72,0.20,0.19,'Offline\n LIBERO videos\n(4 fps, 2 cams)','#e8f0f8')
box(0.27,0.72,0.21,0.19,'V-JEPA 2-AC\nViT-g encoder\n(frozen)','#e8f0f8')
box(0.53,0.72,0.22,0.19,'Action-conditioned\npredictor\n(fine-tuned)','#dcebe1')
box(0.80,0.72,0.18,0.19,'Latent rollout\nz(t+h)','#dcebe1')
arrow(.22,.815,.27,.815); arrow(.48,.815,.53,.815); arrow(.75,.815,.80,.815)
# bottom: actor / SFT
box(0.02,0.28,0.20,0.19,'AR G0.5 VLA\ncurrent observation\nK proposals','#f8ecdc')
box(0.27,0.28,0.21,0.19,'Action -> 4 fps\nstate-delta chunks\n(DROID convention)','#f8ecdc')
box(0.53,0.28,0.22,0.19,'Score with WM:\ngoal / success / progress\nselect best chunk','#f4e3ef')
box(0.80,0.28,0.18,0.19,'SFT + replay\n/ recovery\nAR policy','#f8ecdc')
arrow(.22,.375,.27,.375); arrow(.48,.375,.53,.375); arrow(.75,.375,.80,.375)
arrow(.89,.72,.75,.47)
# labels
ax.text(0.5,0.95,'Latent world model (offline, no simulator calls)',ha='center',fontsize=10,fontweight='bold')
ax.text(0.5,0.08,'Latent planning + self-distillation (simulator only for final acceptance)',ha='center',fontsize=10,fontweight='bold')
ax.set_xlim(0,1); ax.set_ylim(0,1)
fig.tight_layout(); fig.savefig(OUT/'fig_jepa_pipeline.png'); plt.close(fig)
print('figs done')
