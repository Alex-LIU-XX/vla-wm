import json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
p='/mnt/data/wm_robust_vla_data/visual_feats_goal.npz'
z=np.load(p)
fe=torch.tensor(z['feat_ext'],dtype=torch.float32); fw=torch.tensor(z['feat_wrist'],dtype=torch.float32)
sp=torch.tensor(z['proprio'],dtype=torch.float32); ac=torch.tensor(z['actions'],dtype=torch.float32)
ep=z['episode']; task=z['task']; N=len(ep); print('N',N,fe.shape,fw.shape)
# target task 9 excluded
mask=task!=9
idx=np.arange(N-1); ok=(ep[idx+1]==ep[idx]) & mask[idx]
s0=idx[ok]; s1=s0+1
print('transitions',len(s0))
# normalize
F0=torch.cat([fe,fw],1)
mu=F0[mask].mean(0); sd=F0[mask].std(0)+1e-4
pm=sp[mask].mean(0); ps=sp[mask].std(0)+1e-4
nf=(F0-mu)/sd; np_=(sp-pm)/ps
# previous feature (same feature shifted)
prev=torch.cat([torch.zeros(1,2048),nf[:-1]],0)
X=torch.cat([nf[s0],prev[s0],np_[s0],ac[s0]],1)  # 2048+2048+8+7
Y=torch.cat([nf[s1]-nf[s0],np_[s1]-np_[s0]],1) # 2056
# split by episode: last 20% non-target episodes
eps=np.unique(ep[mask]); val_eps=set(eps[-max(1,len(eps)//5):].tolist()); val=np.isin(ep[s0],list(val_eps))
print('train',(~val).sum(),'val',val.sum())
Xtr=torch.tensor(X[~val]).cuda(); Ytr=torch.tensor(Y[~val]).cuda(); Xv=torch.tensor(X[val]).cuda(); Yv=torch.tensor(Y[val]).cuda()
class VWM(nn.Module):
    def __init__(self,din,h=1024):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(din,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,2056))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x)
m=VWM(X.shape[1]).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
t0=time.time()
for step in range(1,20001):
    ix=torch.randint(0,len(Xtr),(256,),device='cuda')
    loss=F.mse_loss(m(Xtr[ix]),Ytr[ix]); opt.zero_grad(); loss.backward(); opt.step()
    if step%2000==0:
        with torch.no_grad(): vl=F.mse_loss(m(Xv),Yv).item()
        print(step,'val',round(vl,6),'t',round(time.time()-t0,1),flush=True)
# metrics: val 1/2/4/8 step feature/proprio errors vs persistence
m.eval()
def rollout_eval(ep_ids, max_h=8):
    errs={h:{'feat':[],'prop':[],'feat_persist':[],'cos':[]} for h in [1,2,4,8]}
    with torch.no_grad():
        for e in ep_ids:
            ids=np.where(ep==e)[0]
            if len(ids)<max_h+2: continue
            for t in ids[:-max_h]:
                z=(F0[t]-mu)/sd; pr=(sp[t]-pm)/ps; prevz=(F0[t-1]-mu)/sd if t>0 else torch.zeros(2048)
                for h in range(1,max_h+1):
                    a=ac[t+h-1]
                    x=torch.cat([z,prevz,pr,a]).float()[None].cuda()
                    dz=m(x)[0].cpu(); z=z+dz[:2048]; pr=pr+dz[2048:]
                    if h in errs:
                        true=(F0[t+h]-mu)/sd
                        errs[h]['feat'].append(((z-true)**2).mean().item())
                        errs[h]['feat_persist'].append((((F0[t]-mu)/sd-true)**2).mean().item())
                        errs[h]['prop'].append(((pr-(sp[t+h]-pm)/ps)**2).mean().item())
                        errs[h]['cos'].append(F.cosine_similarity(z[None],true[None]).item())
                    prevz=z # approximate
    out={}
    for h,v in errs.items(): out[h]={k:float(np.mean(x)) for k,x in v.items()}
    return out
val_eps=[int(e) for e in val_eps]
out={'val':rollout_eval(val_eps),'target_demo':rollout_eval([383])}
# action sensitivity on val transitions: actual action vs shuffled action vs zero
with torch.no_grad():
    a_idx=torch.randperm(len(Xv))[:2048]
    xb=Xv[a_idx]
    y1=m(xb)
    xz=xb.clone(); xz[:,-7:]=0
    yz=m(xz)
print('action pred diff (zero):',float((y1-yz).pow(2).mean()))
out['action_sensitivity']=float((y1-yz).pow(2).mean())
out['final_val_loss']=vl
out['train_time_s']=round(time.time()-t0,1)
torch.save({'model':m.state_dict(),'mu':mu,'sd':sd,'pm':pm,'ps':ps,'target_task':9},'/mnt/data/wm_robust_vla_weights/visual_wm.pt')
json.dump(out,open('/mnt/data/wm_robust_vla_data/visual_wm_metrics.json','w'),indent=2)
print(json.dumps(out,indent=2))
