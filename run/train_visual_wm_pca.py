import json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
z=np.load('/mnt/data/wm_robust_vla_data/visual_feats_goal.npz')
fe=torch.tensor(z['feat_ext'],dtype=torch.float32); fw=torch.tensor(z['feat_wrist'],dtype=torch.float32)
sp=torch.tensor(z['proprio'],dtype=torch.float32); ac=torch.tensor(z['actions'],dtype=torch.float32); ep=z['episode']; task=z['task']; N=len(ep)
mask=task!=9
F0=torch.cat([fe,fw],1)
# fit PCA on non-target frames
Xp=F0[mask].numpy(); mean=Xp.mean(0); U,S,Vt=np.linalg.svd(Xp-mean, full_matrices=False)
for k in [64,128,256]:
    comp=torch.tensor(Vt[:k].T, dtype=torch.float32); # 2048 x k
    Z=(F0-torch.tensor(mean))@comp  # N x k
    idx=np.arange(N-1); ok=(ep[idx+1]==ep[idx]) & mask[idx]; s0=idx[ok]; s1=s0+1
    eps=np.unique(ep[mask]); val_eps=set(eps[-max(1,len(eps)//5):].tolist()); val=np.isin(ep[s0],list(val_eps))
    X=torch.cat([Z[s0],sp[s0],ac[s0]],1).float(); Y=(Z[s1]-Z[s0]).float()
    Xtr=X[~val].cuda(); Ytr=Y[~val].cuda(); Xv=X[val].cuda(); Yv=Y[val].cuda()
    class M(nn.Module):
        def __init__(self,d):
            super().__init__(); self.net=nn.Sequential(nn.Linear(d,512),nn.LayerNorm(512),nn.SiLU(),nn.Linear(512,512),nn.LayerNorm(512),nn.SiLU(),nn.Dropout(0.1),nn.Linear(512,k))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        def forward(self,x): return self.net(x)
    m=M(X.shape[1]).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4); best=1e9; best_state=None
    for step in range(1,6001):
        ix=torch.randint(0,len(Xtr),(256,),device='cuda'); loss=F.mse_loss(m(Xtr[ix]),Ytr[ix]); opt.zero_grad(); loss.backward(); opt.step()
        if step%500==0:
            with torch.no_grad(): vl=F.mse_loss(m(Xv),Yv).item()
            if vl<best: best=vl; best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(best_state)
    with torch.no_grad():
        pred=m(Xv); persist=torch.zeros_like(Yv)
        mse=F.mse_loss(pred,Yv).item(); pm=F.mse_loss(persist,Yv).item()
    print('k',k,'best val',round(best,6),'persist',round(pm,6),'deltaR2',round(1-best/pm,4))
    torch.save({'model':best_state,'k':k,'mean':mean,'comp':Vt[:k].T,'sp_mean':sp[mask].mean(0).numpy(),'sp_std':sp[mask].std(0).numpy()+1e-4},f'/mnt/data/wm_robust_vla_weights/visual_wm_pca{k}.pt')
