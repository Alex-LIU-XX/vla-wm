import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path('/root/workspace/wm_robust_vla')
s=json.load(open(ROOT/'results/reward_transfer_summary.json'))
hs=['1','4','6']; labels=['H=1\n0.25s','H=4\n1.0s','H=6\n1.5s']
real_mae=[s[h]['real_test']['progress_mae'] for h in hs]
imag_mae=[s[h]['imagined']['true_progress_mae'] for h in hs]
real_auc=[s[h]['real_test']['success_auc'] for h in hs]
imag_auc=[s[h]['imagined']['true_success_auc'] for h in hs]
act=[s[h]['actual_future_control']['actual_true_progress_top1'] for h in hs]
head_real=[s[h]['real_future_head_control']['top1_progress'] for h in hs]
head_imag=[s[h]['imagined']['top1_progress'] for h in hs]
x=np.arange(3); w=0.34
fig,axs=plt.subplots(1,3,figsize=(13.2,3.6))
ax=axs[0]
ax.bar(x-w/2,real_mae,w,label='real z(t+H)',color='#4c72b0')
ax.bar(x+w/2,imag_mae,w,label='imagined z(t+H)',color='#b36b39')
for i,(a,b) in enumerate(zip(real_mae,imag_mae)):
    ax.text(i-w/2,a+.004,f'{a:.3f}',ha='center',fontsize=7.5); ax.text(i+w/2,b+.004,f'{b:.3f}',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('progress MAE'); ax.set_ylim(0,.22); ax.set_title('Progress error'); ax.legend(frameon=False,fontsize=7.8)
ax=axs[1]
ax.bar(x-w/2,real_auc,w,label='real',color='#4c72b0'); ax.bar(x+w/2,imag_auc,w,label='imagined',color='#b36b39')
for i,(a,b) in enumerate(zip(real_auc,imag_auc)):
    ax.text(i-w/2,a+.01,f'{a:.3f}',ha='center',fontsize=7.5); ax.text(i+w/2,b+.01,f'{b:.3f}',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,1.05); ax.set_ylabel('success AUC'); ax.set_title('Success discrimination'); ax.legend(frameon=False,fontsize=7.8,loc='lower left')
ax=axs[2]
ax.axhline(.125,color='k',ls=':',lw=1); ax.text(2.45,.132,'chance',ha='right',fontsize=7.5)
ax.plot(x,act,marker='o',lw=2,color='#55a868',label='actual true future\n(progress label)')
ax.plot(x,head_real,marker='s',lw=2,color='#4c72b0',label='head on real futures')
ax.plot(x,head_imag,marker='D',lw=2,color='#b36b39',label='head on imagined futures')
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,.35); ax.set_ylabel('true-action top-1'); ax.set_title('The top-1 test is capped'); ax.legend(frameon=False,fontsize=7.2,loc='upper left')
fig.tight_layout(); fig.savefig(ROOT/'results/figures/fig_reward_transfer.png',bbox_inches='tight')
print('saved')
