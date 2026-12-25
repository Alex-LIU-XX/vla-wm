import sys, json, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
ROOT=Path('/root/workspace/wm_robust_vla'); sys.path.insert(0,str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key,vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');DEV='cuda'
sys.path.insert(0,str(ROOT/'run')); import eval_latent_planner as P
def pool(z,kind='mean'):
    z=F.layer_norm(z.float(),(z.size(-1),)); z=z/(z.norm(dim=-1,keepdim=True)+1e-6)
    if kind=='mean': return z.mean(1)
    if kind=='meanmax': return torch.cat([z.mean(1),z.max(1).values],1)
def main():
    meta=np.load(D/'meta_arrays.npz');S,A,ep,task=meta['state'],meta['action_droid'],meta['episode'],meta['task']
    feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r'); yprog=np.load(D/'yuheng_progress_target.npz')['all']
    _,pred=vjepa2_ac_vit_giant(pretrained=False); st=torch.load('/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_alltarget_euler_best.pt',map_location='cpu',weights_only=False); pred.load_state_dict(_clean_backbone_key(st),strict=True); pred=pred.cuda().to(torch.bfloat16).eval()
    for featkind in ['mean','meanmax']:
        mem_ids=np.array([i for i in range(len(S)) if task[i]==9 and ep[i]<=422])
        # exclude NaN
        mem_ids=mem_ids[~np.isnan(yprog[mem_ids])]
        mem=np.empty((len(mem_ids), 1408 if featkind=='mean' else 2816),np.float32)
        for j in range(0,len(mem_ids),128):
            z=torch.from_numpy(np.asarray(feats[mem_ids[j:j+128]])).to(DEV).float(); mem[j:j+len(z)]=pool(z,featkind).cpu().numpy()
        mem=torch.tensor(mem).cuda(); memn=mem/(mem.norm(dim=1,keepdim=True)+1e-6); memlab=torch.tensor(yprog[mem_ids],device=DEV).float()
        print('feat',featkind,'mem',len(mem_ids),flush=True)
        out={}; rng=np.random.default_rng(0)
        for H in [1,2,4]:
            ids=np.array([i for i in range(len(S)-H) if ep[i] in range(423,433) and ep[i+H]==ep[i]])
            ids=np.sort(rng.choice(ids,128,replace=False)); B=len(ids)
            z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float();z0n=F.layer_norm(z0,(1408,));a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV);s=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
            scores=[]; predprog=[]
            for kind in ['true','zero','neg','swap']+['rand']*4:
                if kind=='true':ac=a
                elif kind=='zero':ac=torch.zeros_like(a)
                elif kind=='neg':ac=-a
                elif kind=='swap':ac=a.flip(1) if H>1 else -a
                else:
                    o=rng.integers(0,len(S)-H,size=B);ac=torch.stack([torch.from_numpy(A[o+h]) for h in range(H)],1).to(DEV)
                pj=P.rollout(pred,z0n,s[:,0],ac); q=pool(pj,featkind); q=q/(q.norm(dim=1,keepdim=True)+1e-6)
                sim=q@memn.T; idx=sim.argmax(1); scores.append(memlab[idx]); 
                if kind=='true': predprog=memlab[idx].cpu().numpy()
            sc=torch.stack(scores,1); r=(sc.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1)
            yt=yprog[ids+H]
            out[str(H)]=dict(n=B,rank_top1=float((r==1).float().mean()),rank_mean=float(r.mean()),mae_true=float(np.abs(predprog-yt).mean()),corr_true=float(np.corrcoef(predprog,yt)[0,1]))
            print(featkind,H,json.dumps(out[str(H)]),flush=True)
        (D/f'yuheng_knn_{featkind}.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
