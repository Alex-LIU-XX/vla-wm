import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq, time
from pathlib import Path
torch.manual_seed(0); np.random.seed(0)
root=Path('/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot')
d=pq.read_table(root/'data/chunk-000/file-000.parquet').to_pandas()
meta=pq.read_table(root/'meta/episodes/chunk-000/file-000.parquet').to_pandas()
target=[int(r.episode_index) for _,r in meta.iterrows() if any(s=='turn on the stove' for s in r.tasks)]
d=d[~d['episode_index'].isin(target)].reset_index(drop=True)
S=np.stack(d['observation.state'].values).astype(np.float32)[:, :7]
A=np.stack(d['action'].values).astype(np.float32); E=d['episode_index'].values
idx=np.arange(len(d)-1); ok=(E[idx+1]==E[idx]); s0,s1,a=S[idx[ok]],S[idx[ok]+1],A[idx[ok]]
s_mean,s_std=S.mean(0),S.std(0)+1e-4; a_mean,a_std=A.mean(0),A.std(0)+1e-4
ns=lambda x:(x-s_mean)/s_std; na=lambda x:(x-a_mean)/a_std
X=np.concatenate([ns(s0),na(a)],1).astype(np.float32); Y=(ns(s1)-ns(s0)).astype(np.float32)
eps=np.unique(E); val_eps=set(eps[-max(1,len(eps)//5):].tolist()); val=np.isin(E[idx[ok]],list(val_eps))
Xtr=torch.tensor(X[~val]).cuda(); Ytr=torch.tensor(Y[~val]).cuda(); Xv=torch.tensor(X[val]).cuda(); Yv=torch.tensor(Y[val]).cuda()
print('train',len(Xtr),'val',len(Xv),flush=True)
class WM(nn.Module):
    def __init__(self,din,dout,h=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(din,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,dout)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x)
m=WM(14,7).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
t0=time.time()
for step in range(1,10001):
    ix=torch.randint(0,len(Xtr),(256,),device='cuda')
    loss=F.mse_loss(m(Xtr[ix]),Ytr[ix]); opt.zero_grad(); loss.backward(); opt.step()
    if step%1000==0:
        with torch.no_grad(): print(step,'val',F.mse_loss(m(Xv),Yv).item(),'t',round(time.time()-t0,1),flush=True)
torch.save({'model':m.state_dict(),'s_mean':s_mean,'s_std':s_std,'a_mean':a_mean,'a_std':a_std,'target_eps':target},'/mnt/data/wm_robust_vla_weights/wm_state.pt')
# multi-step target eval
d2=pq.read_table(root/'data/chunk-000/file-000.parquet').to_pandas(); seq=d2[d2.episode_index==383].reset_index(drop=True)
S2=torch.tensor(seq['observation.state'].values,dtype=torch.float32)[:, :7]; A2=torch.tensor(seq['action'].values,dtype=torch.float32)
Sm,sd=torch.tensor(s_mean),torch.tensor(s_std); Am,ad=torch.tensor(a_mean),torch.tensor(a_std); m.eval()
with torch.no_grad():
    errs={1:[],2:[],4:[],8:[]}
    for t in range(0,len(seq)-8):
        z=(S2[t]-Sm)/sd
        for h in range(1,9):
            a=(A2[t+h-1]-Am)/ad; z=z+m(torch.cat([z,a]).float().cuda()).cpu()
            if h in errs: errs[h].append(torch.norm((z*sd+Sm)-S2[t+h]).item())
    for h in errs: print('target',h,'step err',round(float(np.mean(errs[h])),4))
