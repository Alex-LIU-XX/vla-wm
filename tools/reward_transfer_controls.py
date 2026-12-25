"""Control: can the same reward head rank the true REAL future among random real futures?"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
# reuse the head class without importing training side effects
D = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
import importlib.util
spec = importlib.util.spec_from_file_location("rtc", ROOT / "run" / "reward_transfer_chunk.py")
# import only the class by executing? Avoid; define minimal head here.
class Head(torch.nn.Module):
    def __init__(self, nin=2816, hidden=512, out=2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(nin, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(), torch.nn.Dropout(0.15),
            torch.nn.Linear(hidden, hidden // 2), torch.nn.LayerNorm(hidden // 2), torch.nn.SiLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden // 2, out),
        )
    def forward(self, x):
        return self.net(x)

def load_heads(H):
    heads=[]
    for s in range(5):
        p=Path(f"/mnt/data/wm_robust_vla_weights/jepa_ac_chunk_study/reward_h{H}_seed{s}.pt")
        m=Head(); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); m=m.cuda().eval(); heads.append(m)
    return heads

@torch.no_grad()
def score(heads, X):
    # X: [B,2816] torch
    vals=[]
    for m in heads:
        o=m(X)
        vals.append(torch.stack([o[:,0].sigmoid(),o[:,1]],1))
    a=torch.stack(vals,0).cpu().numpy()
    return a[:,:,0].mean(0), a[:,:,1].mean(0)

meta=np.load(D/'meta_arrays.npz'); S,ep,task=meta['state'],meta['episode'],meta['task']; pooled=np.load(D/'pooled_ext_ln_meanmax.npy',mmap_mode='r')
out={}
for H in [1,4,6]:
    ids=np.array([i for i in range(len(S)-H) if task[i]==9 and ep[i+H]==ep[i] and 413<=ep[i]<=432])
    pool=np.array([i for i in range(len(S)-H) if task[i]==9 and ep[i+H]==ep[i] and 383<=ep[i]<=402])
    heads=load_heads(H); rng=np.random.default_rng(0)
    top1p=[]; top1s=[]; ranks=[]
    for j in range(0,len(ids),32):
        ii=ids[j:j+32]
        true=torch.tensor(np.asarray(pooled[ii+H],dtype=np.float32)).cuda()
        cand=[true]
        for _ in range(7):
            other=rng.choice(pool,size=len(ii),replace=False)
            cand.append(torch.tensor(np.asarray(pooled[other+H],dtype=np.float32)).cuda())
        ps=[]; ss=[]
        for x in cand:
            p,s=score(heads,x); ps.append(p); ss.append(s)
        ps=np.stack(ps,0); ss=np.stack(ss,0)
        top1p.append((ps[1:]<=ps[0]).all(0).mean()); top1s.append((ss[1:]<=ss[0]).all(0).mean())
        ranks.append(1+(ps[1:]>ps[0]).sum(0)+0.5*(ps[1:]==ps[0]).sum(0))
    out[str(H)]={'n':int(len(ids)),'top1_progress':float(np.mean(top1p)),'top1_success':float(np.mean(top1s)),'rank_mean_progress':float(np.concatenate(ranks).mean())}
    print(H,out[str(H)],flush=True)
(D/'chunk_study'/'real_future_control.json').write_text(json.dumps(out,indent=2))
print('saved',D/'chunk_study'/'real_future_control.json')
