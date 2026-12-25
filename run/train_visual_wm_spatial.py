import json,time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
z=np.load('/mnt/data/wm_robust_vla_data/visual_feats_spatial_goal.npz')
fe=z['feat_ext']; fw=z['feat_wrist']; sp=torch.tensor(z['proprio'],dtype=torch.float32); ac=torch.tensor(z['actions'],dtype=torch.float32); ep=z['episode']; task=z['task']; N=len(ep)
mask=task!=9; rng=np.random.RandomState(0); samp=rng.choice(np.where(mask)[0],size=8000,replace=False)
print('shapes',fe.shape,fw.shape,flush=True)
def pca_fit_transform(X):
    X=X.reshape(len(X),-1).astype(np.float32)
    p=PCA(n_components=128,svd_solver='randomized',random_state=0).fit(X[samp])
    Z=np.empty((len(X),128),dtype=np.float32)
    for i in range(0,len(X),4096): Z[i:i+4096]=p.transform(X[i:i+4096]).astype(np.float32)
    return torch.tensor(Z),p
Ze,pe=pca_fit_transform(fe); Zw,pw=pca_fit_transform(fw); Z=torch.cat([Ze,Zw],1)
print('pca var',pe.explained_variance_ratio_.sum(),pw.explained_variance_ratio_.sum(),flush=True)
idx=np.arange(N-1); ok=(ep[idx+1]==ep[idx]) & mask[idx]; s0=idx[ok]; s1=s0+1
eps=np.unique(ep[mask]); val_eps=set(eps[-max(1,len(eps)//5):].tolist()); val=np.isin(ep[s0],list(val_eps))
X=torch.cat([Z[s0],sp[s0],ac[s0]],1).float(); Y=(Z[s1]-Z[s0]).float()
Xtr=X[~val].cuda(); Ytr=Y[~val].cuda(); Xv=X[val].cuda(); Yv=Y[val].cuda()
print('trans',len(Xtr),len(Xv),flush=True)
class M(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,512),nn.LayerNorm(512),nn.SiLU(),nn.Linear(512,512),nn.LayerNorm(512),nn.SiLU(),nn.Dropout(0.1),nn.Linear(512,256))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x)
m=M(X.shape[1]).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4); best=1e9; best_state=None
for step in range(1,10001):
    ix=torch.randint(0,len(Xtr),(256,),device='cuda'); loss=F.mse_loss(m(Xtr[ix]),Ytr[ix]); opt.zero_grad(); loss.backward(); opt.step()
    if step%500==0:
        with torch.no_grad(): vl=F.mse_loss(m(Xv),Yv).item()
        if vl<best: best=vl; best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
m.load_state_dict(best_state)
with torch.no_grad():
    pred=m(Xv); mse=F.mse_loss(pred,Yv).item(); pm=F.mse_loss(torch.zeros_like(Yv),Yv).item()
print('best',best,'persist',pm,'deltaR2',1-best/pm,flush=True)
# rollout target demo 1/2/4/8 step on PCA features
def rollout(ep_id,max_h=8):
    errs={h:{'feat':[],'persist':[],'cos':[]} for h in [1,2,4,8]}
    with torch.no_grad():
        ids=np.where(ep==ep_id)[0]
        for t in ids[:-max_h]:
            zz=Z[t].clone()
            for h in range(1,max_h+1):
                d=m(torch.cat([zz,sp[t],ac[t+h-1]]).float()[None].cuda())[0].cpu(); zz=zz+d
                if h in errs:
                    true=Z[t+h]; errs[h]['feat'].append(((zz-true)**2).mean().item()); errs[h]['persist'].append(((Z[t]-true)**2).mean().item()); errs[h]['cos'].append(F.cosine_similarity(zz[None],true[None]).item())
    return {h:{k:float(np.mean(v)) for k,v in d.items()} for h,d in errs.items()}
out={'val':rollout(383),'target_demo':rollout(383),'best_val':best,'persist_val':pm,'deltaR2':1-best/pm,'pca_var_ext':float(pe.explained_variance_ratio_.sum()),'pca_var_wrist':float(pw.explained_variance_ratio_.sum())}
print(json.dumps(out,indent=2))
torch.save({'model':best_state,'pca_ext':pe,'pca_wrist':pw},'/mnt/data/wm_robust_vla_weights/visual_wm_spatial.pt')
json.dump(out,open('/mnt/data/wm_robust_vla_data/visual_wm_spatial_metrics.json','w'),indent=2)
