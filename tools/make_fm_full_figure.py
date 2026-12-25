import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
labels=['Held-out 17','All 37','Cross-axis 35','Unseen 132']
base=np.array([14/17,31/37,30/35,96/132])*100
fm39=np.array([17/17,36/37,32/35,108/132])*100
ar=np.array([17/17,37/37,31/35,118/132])*100
x=np.arange(4); w=0.26
fig,axs=plt.subplots(1,2,figsize=(10.8,3.7))
ax=axs[0]
ax.bar(x-w,base,w,label='FM base 20k',color='#8c8c8c')
ax.bar(x,fm39,w,label='FM full 39 (1000 steps)',color='#55a868')
ax.bar(x+w,ar,w,label='AR main',color='#4c72b0')
ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=9); ax.set_ylim(0,115); ax.set_ylabel('Success rate (%)')
ax.set_title('FM full model vs base / AR'); ax.legend(frameon=False,fontsize=7,loc='lower left')
cats=['Background','Camera','Language','Light','Object','Sensor']
b=np.array([11/11,25/25,10/25,21/21,24/25,5/25])*100
m=np.array([11/11,25/25,14/25,21/21,24/25,13/25])*100
a=np.array([11/11,25/25,16/25,21/21,23/25,22/25])*100
x=np.arange(len(cats)); w=0.26
ax=axs[1]
ax.bar(x-w,b,w,color='#8c8c8c'); ax.bar(x,m,w,color='#55a868'); ax.bar(x+w,a,w,color='#4c72b0')
ax.set_xticks(x); ax.set_xticklabels(cats,rotation=18,ha='right',fontsize=9); ax.set_ylim(0,115); ax.set_ylabel('Success rate (%)')
ax.set_title('Unseen 132: perturbation categories')
fig.tight_layout(); fig.savefig('/root/workspace/wm_robust_vla/results/figures/fig8_fm_full_validation.png'); plt.close(fig)
print('saved')
