import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');OUT=Path('/root/workspace/wm_robust_vla/results/figures')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180})
Y=np.load(D/'yuheng_progress_target.npz')['all']; M=np.load(D/'meta_arrays.npz');ep=M['episode'];task=M['task']
fig,axs=plt.subplots(1,2,figsize=(9.2,3.5))
for e,c in [(383,'#4c72b0'),(384,'#55a868'),(400,'#dd8452'),(432,'#8172b3')]:
 ids=np.where(ep==e)[0]; p=Y[ids]; axs[0].plot(np.arange(len(p)),p,marker='o',ms=3,lw=1.6,label=f'ep {e}',color=c)
axs[0].set_xlabel('4 fps frame'); axs[0].set_ylabel('Yuheng predicted progress'); axs[0].set_ylim(-0.02,1.02)
axs[0].set_title('Yuheng progress from one demo (ep 383 refs)'); axs[0].legend(frameon=False,ncol=2,fontsize=7.5)
# bar compare task ranking
fig2=fig
# data
lat=[0.863,0.486,0.409]; glow=[0.227,0.164,0.203]; yu=[0.141,0.109,0.172]; q=[0.125,0.219,0.156]
x=np.arange(3);w=0.2
axs[1].bar(x-1.5*w,lat,w,label='latent future error',color='#55a868')
axs[1].bar(x-0.5*w,glow,w,label='glow phase head',color='#4c72b0')
axs[1].bar(x+0.5*w,yu,w,label='Yuheng reward head',color='#dd8452')
axs[1].bar(x+1.5*w,q,w,label='Yuheng Q(z,a)',color='#8172b3')
axs[1].axhline(0.125,color='k',ls=':',lw=1); axs[1].text(2.35,0.14,'chance',ha='right',fontsize=8)
axs[1].set_xticks(x); axs[1].set_xticklabels(['h=1','h=2','h=4']); axs[1].set_ylim(0,1); axs[1].set_ylabel('true-action top-1')
axs[1].set_title('Reward ranking with imagined latents'); axs[1].legend(frameon=False,fontsize=7,ncol=2,loc='upper left',bbox_to_anchor=(0,0.92))
fig.tight_layout(); fig.savefig(OUT/'fig_yuheng.png'); plt.close(fig)
print('saved')
