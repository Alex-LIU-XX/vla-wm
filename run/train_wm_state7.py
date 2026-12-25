import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
torch.manual_seed(0); np.random.seed(0)
root=Path('/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot')
d=pq.read_table(root/'data/chunk-000/file-000.parquet').to_pandas()
meta=pq.read_table(root/'meta/episodes/chunk-000/file-000.parquet').to_pandas()
# exclude target task episodes
target=[int(r.episode_index) for _,r in meta.iterrows() if any(s=='turn on the stove' for s in r.tasks)]
mask=~d['episode_index'].isin(target)
d=d[mask].reset_index(drop=True)
S=np.stack(d['observation.state'].values).astype(np.float32)[:, :7]
A=np.stack(d['action'].values).astype(np.float32)
E=d['episode_index'].values
# build transitions within episodes
idx=np.arange(len(d)-1)
ok=(E[idx+1]==E[idx])
s0,s1,a=S[idx[ok]],S[idx[ok]+1],A[idx[ok]]
print('transitions',len(s0),'state',s0.shape,'action',a.shape)
# norm
s_mean,s_std=S.mean(0),S.std(0)+1e-4; a_mean,a_std=A.mean(0),A.std(0)+1e-4
def norm_s(x): return (x-s_mean)/s_std
def denorm_s(x): return x*s_std+s_mean
def norm_a(x): return (x-a_mean)/a_std
X=np.concatenate([norm_s(s0),norm_a(a)],1); Y=norm_s(s1)-norm_s(s0)
# split by episode: last 20% episodes val
eps=np.unique(E); val_eps=set(eps[-max(1,len(eps)//5):].tolist())
val=np.isin(E[idx[ok]],list(val_eps))
tr=~val
print('train',tr.sum(),'val',val.sum())
class WM(nn.Module):
    def __init__(self,din,dout,h=256):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(din,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,dout))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x)
model=WM(X.shape[1],7).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
ds=TensorDataset(torch.tensor(X[tr]),torch.tensor(Y[tr]))
dl=DataLoader(ds,batch_size=256,shuffle=True,num_workers=0)
Xv=torch.tensor(X[val]).cuda(); Yv=torch.tensor(Y[val]).cuda()
for step in range(1,5001):
    for xb,yb in dl:
        xb,yb=xb.cuda(),yb.cuda()
        pred=model(xb)
        loss=F.mse_loss(pred,yb)
        opt.zero_grad(); loss.backward(); opt.step()
    if step%1000==0:
        with torch.no_grad(): vl=F.mse_loss(model(Xv),Yv).item()
        print(step, 'val mse', vl, flush=True)
# save
torch.save({'model':model.state_dict(),'s_mean':s_mean,'s_std':s_std,'a_mean':a_mean,'a_std':a_std,'target_eps':target}, '/mnt/data/wm_robust_vla_weights/wm_state.pt')
# multistep rollout eval on target episodes (full state)
# load target transitions
d2=pq.read_table(root/'data/chunk-000/file-000.parquet').to_pandas()
m=d2['episode_index']==383; seq=d2[m].reset_index(drop=True)
S2=torch.tensor(seq['observation.state'].values,dtype=torch.float32)[:, :7]; A2=torch.tensor(seq['action'].values,dtype=torch.float32)
Sm,sd=torch.tensor(s_mean),torch.tensor(s_std); Am,ad=torch.tensor(a_mean),torch.tensor(a_std)
model.eval()
with torch.no_grad():
    z=(S2[0]-Sm)/sd
    errs={1:[],2:[],4:[],8:[]}
    for t in range(0,len(seq)-8):
        z=(S2[t]-Sm)/sd
        for h in range(1,9):
            a=(A2[t+h-1]-Am)/ad
            z=z+model(torch.cat([z,a]).float().cuda()).cpu()
            if h in errs:
                errs[h].append(torch.norm((z*sd+Sm)-S2[t+h]).item())
    for h in errs: print('target task',h,'step pos norm err mean',np.mean(errs[h]))
