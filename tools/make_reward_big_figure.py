import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path('/root/workspace/wm_robust_vla')
old=json.load(open(ROOT/'results/reward_transfer_summary.json'))
new=json.load(open(ROOT/'results/reward_transfer_big30_summary.json'))
# old keys '1','4','6'; new keys '4_real','4_both','6_real','6_both'
H=['4','6']; labels=['H=4 (1.0s)','H=6 (1.5s)']
series=[('20 real',[(old[h]['imagined']['true_progress_mae'],old[h]['imagined']['true_success_auc'],old[h]['imagined']['top1_progress']) for h in H],'#8c8c8c'),
        ('30 real',[(new[f'{h}_real']['imagined']['true_progress_mae'],new[f'{h}_real']['imagined']['true_success_auc'],new[f'{h}_real']['imagined']['top1_progress']) for h in H],'#4c72b0'),
        ('30 real+imag',[(new[f'{h}_both']['imagined']['true_progress_mae'],new[f'{h}_both']['imagined']['true_success_auc'],new[f'{h}_both']['imagined']['top1_progress']) for h in H],'#55a868')]
x=np.arange(2); w=.26
fig,axs=plt.subplots(1,3,figsize=(12.6,3.5))
for ax,idx,title,ylab,ylim in [(axs[0],0,'Imagined progress error','MAE',(0,.19)),(axs[1],1,'Imagined success AUC','AUC',(0,1.05)),(axs[2],2,'Imagined true-action top-1','top-1',(0,.34))]:
    for k,(name,vals,color) in enumerate(series):
        v=[vals[i][idx] for i in range(2)]
        bars=ax.bar(x+(k-1)*w,v,w,label=name,color=color)
        for b,val in zip(bars,v):
            ax.text(b.get_x()+b.get_width()/2,val+(.004 if idx==0 else .012),f'{val:.3f}',ha='center',fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_title(title); ax.set_ylabel(ylab); ax.set_ylim(*ylim)
    if ax is axs[2]: ax.axhline(.125,color='k',ls=':',lw=1)
axs[0].legend(frameon=False,fontsize=7.6,loc='upper left')
fig.tight_layout(); fig.savefig(ROOT/'results/figures/fig_reward_transfer_big.png',bbox_inches='tight')
print('saved')
