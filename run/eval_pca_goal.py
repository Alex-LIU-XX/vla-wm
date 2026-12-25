"""Goal ranking in PCA subspaces of mean-pooled 2-AC features (feature PCA vs dynamic PCA)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
ROOT=Path('/root/workspace/wm_robust_vla'); sys.path.insert(0,str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key,vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');DEV='cuda'
sys.path.insert(0,str(ROOT/'run')); import eval_latent_planner as P
meta=np.load(D/'meta_arrays.npz');S,A,ep,task=meta['state'],meta['action_droid'],meta['episode'],meta['task'];feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r')
# mean-pool all features normalized
Z=np.empty((len(ep),1408),np.float32)
for i in range(0,len(ep),128):
 z=F.layer_norm(torch.from_numpy(np.asarray(feats[i:i+128])).float(),(1408,)); Z[i:i+len(z)]=z.mean(1).numpy()
tr=np.isin(ep,np.arange(383,423)); te=set(range(423,433))
# PCA of features (centered) and temporal differences
def pca(X,k):
 X=torch.from_numpy(X).float(); mu=X.mean(0); Xc=X-mu; C=Xc.T@Xc/len(X); ev,V=torch.linalg.eigh(C); order=torch.argsort(ev,descending=True)[:k]; return mu,V[:,order],ev[order]
mu_f,V_f,ev_f=pca(Z[tr],128)
# temporal differences within train target episodes
diffs=[]
for e in np.unique(ep[tr]):
 ids=np.where(ep==e)[0]; diffs.append(Z[ids[1:]]-Z[ids[:-1]])
DIF=np.concatenate(diffs,0); mu_d,V_d,ev_d=pca(DIF,128)
print('dyn top128 explained fraction',float(ev_d.sum()/ (DIF**2).sum(1).mean()),flush=True)
# load model
_,pred=vjepa2_ac_vit_giant(pretrained=False); st=torch.load('/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_alltarget_800_best.pt',map_location='cpu',weights_only=False); pred.load_state_dict(_clean_backbone_key(st),strict=True); pred=pred.cuda().to(torch.bfloat16).eval()
# goals in full feature mean space
demo=np.where(ep==383)[0]; g_f=torch.from_numpy(Z[demo[-1]]).to(DEV)
fin={int(e):torch.from_numpy(Z[np.where(ep==e)[0][-1]]).to(DEV) for e in np.unique(ep)}
# candidate rank test
rng=np.random.default_rng(0); out={}
for H in [1,2,4]:
 ids=np.array([i for i in range(len(S)-H) if ep[i] in te and ep[i+H]==ep[i]])
 ids=np.sort(rng.choice(ids,128,replace=False))
 z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float(); z0n=F.layer_norm(z0,(1408,)); a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV); s=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
 preds=[]
 for kind in ['true','zero','neg','swap']+['rand']*4:
  if kind=='true':ac=a
  elif kind=='zero':ac=torch.zeros_like(a)
  elif kind=='neg':ac=-a
  elif kind=='swap':ac=a.flip(1) if H>1 else -a
  else:
   o=rng.integers(0,len(S)-H,size=len(ids)); ac=torch.stack([torch.from_numpy(A[o+h]) for h in range(H)],1).to(DEV)
  z= P.rollout(pred,z0n,s[:,0],ac); zz=F.layer_norm(z,(1408,)); preds.append(zz.mean(1))
 G=torch.from_numpy(Z[ids+H]).to(DEV)  # true future mean
 # true target also project
 for name,(mu,V,ev) in [('feat',(mu_f,V_f,ev_f)),('dyn',(mu_d,V_d,ev_d))]:
  mu=mu.to(DEV); V=V.to(DEV)
  gp=((g_f-mu)@V).unsqueeze(0); pp=[((x-mu)@V) for x in preds]
  # score by distance to demo goal and latent future error
  sd=torch.stack([((x-gp)**2).mean(1) for x in pp],1)
  se=torch.stack([((x-((G-mu)@V))**2).mean(1) for x in pp],1)
  for suffix,M in [('goal',sd),('future',se)]:
   r=(M.argsort(1)==0).nonzero()[:,1].float().add(1)
   out.setdefault(str(H),{})[f'{name}_{suffix}_top1']=float((r==1).float().mean()); out[str(H)][f'{name}_{suffix}_rank']=float(r.mean())
 print(H,json.dumps(out[str(H)]),flush=True)
(D/'pca_goal_metrics.json').write_text(json.dumps(out,indent=2))
