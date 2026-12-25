import json, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac')
M=np.load(D/'meta_arrays.npz'); ep=M['episode']; task=M['task']; frames=np.load(D/'frames_ext_256.npy',mmap_mode='r')
Y=np.load(D/'yuheng_progress_target.npz'); prog=Y['all']
# glow phase
succ_label=np.zeros(len(ep),np.float32); phase=np.zeros(len(ep),np.float32)
for e in np.unique(ep[task==9]):
    ids=np.where(ep==e)[0]; counts=[]
    for i in ids:
        x=np.asarray(frames[i]).astype(np.float32)/255; r,g,b=x[...,0],x[...,1],x[...,2]
        counts.append(((r>0.45)&(g<0.25)&(b<0.25)&(r-g>0.3)).sum())
    hit=np.where(np.array(counts)>10)[0]; ts=int(hit[0]) if len(hit) else len(ids)-1
    succ_label[ids[ts:]]=1; phase[ids]=np.minimum(np.arange(len(ids))/max(1,ts),1)
rows=[]
for e in np.unique(ep[task==9]):
    ids=np.where(ep==e)[0]; p=prog[ids]; t=np.arange(len(ids))
    rho=spearmanr(t,p).statistic
    rows.append(dict(episode=int(e),start=float(p[0]),end=float(p[-1]),max=float(p.max()),min=float(p.min()),rho=float(rho),mono=float(np.mean(np.diff(p)>=-0.02)),n=int(len(ids)),glow_start=int(np.argmax(succ_label[ids])),last_succ=float(succ_label[ids][-1])))
ids=np.where(task==9)[0]; y=prog[ids]; yp=phase[ids]; ys=succ_label[ids]
# AUC using progress
pos=y[ys==1]; neg=y[ys==0]
auc=float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean())
res=dict(n=len(ids),episodes=rows,mean_rho=float(np.mean([r['rho'] for r in rows])),mean_start=float(np.mean([r['start'] for r in rows])),mean_end=float(np.mean([r['end'] for r in rows])),succ_auc=auc,corr_with_glow_phase=float(np.corrcoef(y,yp)[0,1]),mae_vs_glow_phase=float(np.abs(y-yp).mean()),end_gt_0_99=float(np.mean([r['end']>0.99 for r in rows])),start_lt_0_01=float(np.mean([r['start']<0.01 for r in rows])))
Path(D/'yuheng_analysis.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res,indent=2))
