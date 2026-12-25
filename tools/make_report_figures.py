import json, re, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
out=Path('/root/workspace/wm_robust_vla/results/figures'); out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
base='/root/workspace/wm_robust_vla/results/eval_plus_goal37'
# 1 main
fig,axs=plt.subplots(1,2,figsize=(9,3.4))
for ax,title,labels,vals,tot in [
 (axs[0],'All 37 robot-initial tasks',['Base AR20k','WM recovery'],[27,37],37),
 (axs[1],'Held-out 17 tasks',['Base AR20k','One-demo','WM recovery'],[13,13,17],17)]:
    bars=ax.bar(labels,vals,color=['#8c8c8c','#4c72b0','#55a868'][:len(labels)])
    ax.set_ylim(0,tot*1.18); ax.set_ylabel('Successes'); ax.set_title(title)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.25,f'{v}/{tot}',ha='center',fontsize=10)
fig.tight_layout(); fig.savefig(out/'fig1_main_results.png'); plt.close(fig)
# 2 cross axis
rows={}
for name in ['base_axis35','random_all_axis35']:
    rows[name]=[json.loads(l) for l in open(f'{base}/{name}/libero_goal/episodes.jsonl')]
cats=['Background Textures','Robot Initial States','Camera Viewpoints','Language Instructions','Sensor Noise','Objects Layout','Light Conditions']
b=[sum(r['success'] for r in rows['base_axis35'] if r['category']==c) for c in cats]
m=[sum(r['success'] for r in rows['random_all_axis35'] if r['category']==c) for c in cats]
x=np.arange(len(cats)); w=0.38
fig,ax=plt.subplots(figsize=(9,3.6))
ax.bar(x-w/2,b,w,label='Base AR20k',color='#8c8c8c'); ax.bar(x+w/2,m,w,label='WM recovery',color='#55a868')
ax.set_xticks(x); ax.set_xticklabels(cats,rotation=20,ha='right'); ax.set_ylim(0,5.8); ax.set_ylabel('Successes / 5'); ax.legend(frameon=False)
for i,(bb,mm) in enumerate(zip(b,m)): ax.text(i-w/2,bb+.1,str(bb),ha='center',fontsize=9); ax.text(i+w/2,mm+.1,str(mm),ha='center',fontsize=9)
ax.set_title('Cross-axis robustness (5 tasks per perturbation)')
fig.tight_layout(); fig.savefig(out/'fig2_cross_axis.png'); plt.close(fig)
# 3 visual WM delta R2
labels=['Global\n2048 MLP','PCA64','PCA128','PCA256','Spatial\nPCA256']
vals=[(0.3371673822402954-0.2349326875348633)/0.2349326875348633,0.0072,0.0182,0.0202,0.0121]
fig,ax=plt.subplots(figsize=(7.2,3.2))
colors=['#c44e52','#4c72b0','#4c72b0','#4c72b0','#dd8452']
bars=ax.bar(labels,vals,color=colors); ax.axhline(0,color='k',lw=.8); ax.set_ylabel('Delta R² vs persistence')
ax.set_title('Visual latent world model: relative improvement over persistence')
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+(0.005 if v>=0 else -0.02),f'{v:+.3f}',ha='center',fontsize=9)
ax.set_ylim(-0.48,0.05)
fig.tight_layout(); fig.savefig(out/'fig3_visual_wm.png'); plt.close(fig)
# 4 training loss
s=open('/root/workspace/wm_robust_vla/logs/train_random_all.log').read()
d={}
for a,b in re.findall(r'Step (\d+), Loss: ([0-9.]+)',s): d[int(a)]=float(b)
steps=sorted(d); loss=np.array([d[i] for i in steps]);
k=15; sm=np.convolve(loss,np.ones(k)/k,mode='valid')
fig,ax=plt.subplots(figsize=(7.2,3.2))
ax.plot(steps,loss,alpha=.25,color='#4c72b0',label='per-step')
ax.plot(steps[k-1:],sm,color='#4c72b0',lw=1.8,label='moving avg')
ax.set_xlabel('fine-tune step'); ax.set_ylabel('CE loss'); ax.set_title('G0.5 fine-tune on one demo + 18 WM recovery episodes')
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/'fig4_train_loss.png'); plt.close(fig)
# 5 WM multistep
h=['1','2','4','8']; e=[0.0141,0.0279,0.0541,0.0994]
fig,ax=plt.subplots(figsize=(5.2,3.0)); ax.plot(h,e,marker='o',color='#4c72b0'); ax.set_xlabel('horizon (steps)'); ax.set_ylabel('state error (norm)'); ax.set_title('State WM multi-step prediction error')
for xx,yy in zip(h,e): ax.text(xx,yy+0.006,f'{yy:.3f}',ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(out/'fig5_wm_error.png'); plt.close(fig)
print('done')
