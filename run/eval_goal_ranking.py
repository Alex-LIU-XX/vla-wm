"""Rank candidate action chunks by latent distance to goal (demo final / oracle episode final)."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path('/root/workspace/wm_robust_vla'); sys.path.insert(0,str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key,vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); DEV='cuda'
def e2m(a):
 cx,cy,cz=np.cos(a[...,0]),np.cos(a[...,1]),np.cos(a[...,2]);sx,sy,sz=np.sin(a[...,0]),np.sin(a[...,1]),np.sin(a[...,2]);return np.stack([np.stack([cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],-1),np.stack([sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],-1),np.stack([-sy,cy*sx,cy*cx],-1)],-2)
def m2e(R): return np.stack([np.arctan2(R[...,2,1],R[...,2,2]),np.arctan2(-R[...,2,0],np.sqrt(R[...,2,1]**2+R[...,2,2]**2)),np.arctan2(R[...,1,0],R[...,0,0])],-1)
def np_(p,a): return np.concatenate([p[:,:3]+a[:,:3],m2e(e2m(a[:,3:6])@e2m(p[:,3:6])),np.clip(p[:,6:7]+a[:,6:7],0,1)],1).astype(np.float32)
@torch.no_grad()
def roll(pred,z0,s0,act):
 B,H,_=act.shape; z=F.layer_norm(z0.float(),(z0.size(-1),)).reshape(B,256,-1); ah=[];sh=[];st=s0.clone()
 for h in range(H):
  ah.append(act[:,h].unsqueeze(1)); sh.append(st.unsqueeze(1)); p=pred(z.to(torch.bfloat16),torch.cat(ah,1).to(torch.bfloat16),torch.cat(sh,1).to(torch.bfloat16))[:,-256:].float(); p=F.layer_norm(p,(p.size(-1),)); z=torch.cat([z,p.reshape(B,256,-1)],1); st=torch.from_numpy(np_(st.cpu().numpy(),act[:,h].cpu().numpy())).to(st.device)
 return F.layer_norm(z[:,-256:],(z.size(-1),))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--ckpt',default='/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_demo383_500b_best.pt');ap.add_argument('--eps',default='408-432');ap.add_argument('--horizons',default='1,2,3,4');ap.add_argument('--n',type=int,default=256);args=ap.parse_args()
 meta=np.load(D/'meta_arrays.npz');S,A,ep,task=meta['state'],meta['action_droid'],meta['episode'],meta['task'];feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r')
 _,pred=vjepa2_ac_vit_giant(pretrained=False);st=torch.load(args.ckpt,map_location='cpu',weights_only=False);pred.load_state_dict(_clean_backbone_key(st),strict=True);pred=pred.cuda().to(torch.bfloat16).eval()
 # goals: demo final and each episode's final (oracle)
 demo_ids=np.where(ep==383)[0]; g_demo=torch.from_numpy(np.asarray(feats[demo_ids[-1]])).to(DEV).float(); g_demo=F.layer_norm(g_demo,(g_demo.size(-1),))
 fin={}
 for e in np.unique(ep):
  ids=np.where(ep==e)[0]; g=torch.from_numpy(np.asarray(feats[ids[-1]])).to(DEV).float(); fin[int(e)]=F.layer_norm(g,(g.size(-1),))
 lo,hi=[int(x) for x in args.eps.split('-')]; eps=set(range(lo,hi+1)); rng=np.random.default_rng(0); out={}
 for H in [int(x) for x in args.horizons.split(',')]:
  sel=np.array([i for i in range(len(S)-H) if ep[i] in eps and ep[i+H]==ep[i]])
  if len(sel)>args.n: sel=np.sort(rng.choice(sel,args.n,replace=False))
  ranks_demo=[]; ranks_or=None; ranks_err=[]; ranks_or_list=[]
  for j in range(0,len(sel),32):
   ids=sel[j:j+32];B=len(ids);z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float();z0n=F.layer_norm(z0,(z0.size(-1),));zt=torch.from_numpy(np.asarray(feats[ids+H])).to(DEV).float();ztn=F.layer_norm(zt,(zt.size(-1),))
   a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV);s=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
   scores=[]; goals_or=[]
   for kind in ['true','zero','neg','swap']+['rand']*4:
    if kind=='true': ac=a
    elif kind=='zero': ac=torch.zeros_like(a)
    elif kind=='neg': ac=-a
    elif kind=='swap': ac=a.flip(1) if H>1 else -a
    else:
     other=rng.integers(0,len(S)-H,size=B); ac=torch.stack([torch.from_numpy(A[other+h]) for h in range(H)],1).to(DEV)
    pj=roll(pred,z0n,s[:,0],ac); scores.append(pj); goals_or.append(((pj-ztn)**2).mean((1,2)))
   # score by goal distance (negative) then rank
   for k,pj in enumerate(scores):
    pass
   sd=torch.stack([((pj-g_demo)**2).mean((1,2)) for pj in scores],1)
   go=torch.stack([fin[int(e)] for e in ep[ids]],0)
   so=torch.stack([((pj-go)**2).mean((1,2)) for pj in scores],1)
   serr=torch.stack(goals_or,1)
   ranks_demo+=(sd.argsort(1)==0).nonzero()[:,1].float().add(1).cpu().tolist()
   ranks_or_list+=(so.argsort(1)==0).nonzero()[:,1].float().add(1).cpu().tolist()
   ranks_err+=(serr.argsort(1)==0).nonzero()[:,1].float().add(1).cpu().tolist()
  out[str(H)]=dict(n=len(sel),goal_demo_top1=float(np.mean(np.array(ranks_demo)==1)),goal_demo_rank=float(np.mean(ranks_demo)),goal_oracle_top1=float(np.mean(np.array(ranks_or_list)==1)),goal_oracle_rank=float(np.mean(ranks_or_list)),latent_error_top1=float(np.mean(np.array(ranks_err)==1)),latent_error_rank=float(np.mean(ranks_err)))
  print(H,json.dumps(out[str(H)]),flush=True)
 (D/'goal_ranking_metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
