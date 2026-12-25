"""Test whether the learned latent reward/progress head can score WM rollouts."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path('/root/workspace/wm_robust_vla'); sys.path.insert(0, str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig_rope=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig_rope(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); DEV='cuda'

class Head(nn.Module):
    def __init__(self,nin=2816,hidden=512,out=2):
        super().__init__(); self.net=nn.Sequential(nn.Linear(nin,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(0.15),nn.Linear(hidden,hidden//2),nn.LayerNorm(hidden//2),nn.SiLU(),nn.Dropout(0.1),nn.Linear(hidden//2,out))
    def forward(self,x): return self.net(x)

def euler_to_matrix(a):
    cx,cy,cz=np.cos(a[...,0]),np.cos(a[...,1]),np.cos(a[...,2]); sx,sy,sz=np.sin(a[...,0]),np.sin(a[...,1]),np.sin(a[...,2])
    return np.stack([np.stack([cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],-1),np.stack([sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],-1),np.stack([-sy,cy*sx,cy*cx],-1)],-2)
def matrix_to_euler(R):
    return np.stack([np.arctan2(R[...,2,1],R[...,2,2]),np.arctan2(-R[...,2,0],np.sqrt(R[...,2,1]**2+R[...,2,2]**2)),np.arctan2(R[...,1,0],R[...,0,0])],-1)
def new_pose(pose,act):
    xyz=pose[:,:3]+act[:,:3]; ang=matrix_to_euler(euler_to_matrix(act[:,3:6])@euler_to_matrix(pose[:,3:6])); return np.concatenate([xyz,ang,np.clip(pose[:,6:7]+act[:,6:7],0,1)],1).astype(np.float32)

@torch.no_grad()
def rollout(pred,z0,s0,actions,chunk=128):
    B,H,_=actions.shape; z=F.layer_norm(z0.float(),(z0.size(-1),)).reshape(B,256,-1); a_hist=[]; s_hist=[]; state=s0.clone()
    for h in range(H):
        a_hist.append(actions[:,h].unsqueeze(1)); s_hist.append(state.unsqueeze(1))
        p=pred(z.to(torch.bfloat16),torch.cat(a_hist,1).to(torch.bfloat16),torch.cat(s_hist,1).to(torch.bfloat16))[:,-256:].float()
        p=F.layer_norm(p,(p.size(-1),)); z=torch.cat([z,p.reshape(B,256,-1)],1)
        state=torch.from_numpy(new_pose(state.cpu().numpy(),actions[:,h].cpu().numpy())).to(state.device)
    return z[:,-256:]

@torch.no_grad()
def score_head(head,z):
    b=z.reshape(-1,256,z.size(-1)); b=b/(b.norm(dim=-1,keepdim=True)+1e-6)
    x=torch.cat([b.mean(1),b.max(1).values],1)
    return head(x)

def glow_counts(ep,task,frames):
    succ=np.zeros(len(ep),np.float32); phase=np.zeros(len(ep),np.float32)
    for e in np.unique(ep[task==9]):
        ids=np.where(ep==e)[0]; counts=[]
        for i in ids:
            x=np.asarray(frames[i]).astype(np.float32)/255; r,g,b=x[...,0],x[...,1],x[...,2]
            counts.append(((r>0.45)&(g<0.25)&(b<0.25)&(r-g>0.3)).sum())
        hit=np.where(np.array(counts)>10)[0]; ts=int(hit[0]) if len(hit) else len(ids)-1
        succ[ids[ts:]]=1; phase[ids]=np.minimum(np.arange(len(ids))/max(1,ts),1)
    return succ,phase

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',default='/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_demo383_500b_best.pt'); ap.add_argument('--reward',default=str(D/'reward_head_holdout_ext.pt')); ap.add_argument('--eps',default='408-432'); ap.add_argument('--horizon',default='2,4'); ap.add_argument('--n',type=int,default=256); args=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=True
    meta=np.load(D/'meta_arrays.npz'); S,A,ep,task=meta['state'],meta['action_droid'],meta['episode'],meta['task']; feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r')
    frames=np.load(D/'frames_ext_256.npy',mmap_mode='r'); succ,phase=glow_counts(ep,task,frames)
    _,pred=vjepa2_ac_vit_giant(pretrained=False); st=torch.load(args.ckpt,map_location='cpu',weights_only=False); pred.load_state_dict(_clean_backbone_key(st),strict=True); pred=pred.cuda().to(torch.bfloat16).eval()
    head=Head(); head.load_state_dict(torch.load(args.reward,map_location='cpu',weights_only=False)); head=head.cuda().eval()
    lo,hi=[int(x) for x in args.eps.split('-')]; eps=set(range(lo,hi+1))
    rng=np.random.default_rng(0)
    out={}
    for H in [int(x) for x in args.horizon.split(',')]:
        sel=[]
        for i in range(len(S)-H):
            if ep[i] in eps and ep[i+H]==ep[i]: sel.append(i)
        sel=np.array(sel)
        if len(sel)>args.n: sel=np.sort(rng.choice(sel,args.n,replace=False))
        met=dict(phase_pred=[],phase_true=[],phase0=[],succ_pred=[],rank_top1=0,rank_mean=[],true_succ=0)
        ranks=[]
        for j in range(0,len(sel),32):
            ids=sel[j:j+32]; B=len(ids)
            z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float(); z0n=F.layer_norm(z0,(z0.size(-1),))
            zt=torch.from_numpy(np.asarray(feats[ids+H])).to(DEV).float(); ztn=F.layer_norm(zt,(zt.size(-1),))
            a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV)
            st0=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
            zp=rollout(pred,z0n,st0[:,0],a)
            sc=score_head(head,zp); sc0=score_head(head,z0n)
            met['phase_pred']+=sc[:,1].cpu().tolist(); met['phase_true']+=phase[ids+H].tolist(); met['phase0']+=(phase[ids]).tolist(); met['succ_pred']+=sc[:,0].sigmoid().cpu().tolist()
            # candidate set: 0 true, 1 zero, 2 neg, 3 swap, 4-7 random (global action chunks)
            losses=[]
            for kind in ['true','zero','neg','swap']+['rand']*4:
                if kind=='true': ac=a
                elif kind=='zero': ac=torch.zeros_like(a)
                elif kind=='neg': ac=-a
                elif kind=='swap': ac=a.flip(1) if H>1 else -a
                else:
                    other=rng.integers(0,len(S)-H,size=B); ac=torch.stack([torch.from_numpy(A[other+h]) for h in range(H)],1).to(DEV)
                with torch.no_grad(): pj=rollout(pred,z0n,st0[:,0],ac); sj=score_head(head,pj)
                losses.append(sj[:,1])
            lt=torch.stack(losses,1)
            ranks+=(lt.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1).cpu().tolist()
        pr=np.array(met['phase_pred']); pt=np.array(met['phase_true']); p0=np.array(met['phase0'])
        # rank correlation
        def corr(a,b): return float(np.corrcoef(a,b)[0,1])
        out[str(H)]=dict(n=len(sel),phase_mae=float(np.abs(pr-pt).mean()),phase_corr=corr(pr,pt),phase_gain_corr=corr(pr-p0,pt-p0),phase_true_mean=float(pt.mean()),phase_pred_mean=float(pr.mean()),succ_pred_mean=float(np.mean(met['succ_pred'])),success_auc=float(((np.array(met['succ_pred'])[succ[sel+H]==1][:,None]>np.array(met['succ_pred'])[succ[sel+H]==0][None,:]).mean()+0.5*(np.array(met['succ_pred'])[succ[sel+H]==1][:,None]==np.array(met['succ_pred'])[succ[sel+H]==0][None,:]).mean()) if (succ[sel+H]==1).any() else float('nan')),rank_top1=float(np.mean(np.array(ranks)==1)),rank_mean=float(np.mean(ranks)))
        print(H,json.dumps(out[str(H)]),flush=True)
    Path(args.out if False else D/'latent_planner_metrics.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__': main()
