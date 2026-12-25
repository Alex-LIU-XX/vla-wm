import sys, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
ROOT=Path('/root/workspace/wm_robust_vla'); sys.path.insert(0,str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key,vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');DEV='cuda'
sys.path.insert(0,str(ROOT/'run')); import eval_latent_planner as P
from train_yuheng_progress_head import PHead
class Wrap(nn.Module):
    def __init__(self,h): super().__init__(); self.h=h
    def forward(self,x): return torch.stack([torch.zeros(x.size(0),device=x.device),self.h(x)],1)
class W2(nn.Module):
    def __init__(self,h): super().__init__(); self.h=h
    def forward(self,x): return self.h(x)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--head',default='yuheng_progress_head_real.pt'); ap.add_argument('--out',default='yuheng_progress_planner_metrics.json'); args=ap.parse_args()
    meta=np.load(D/'meta_arrays.npz');S,A,ep=meta['state'],meta['action_droid'],meta['episode'];feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r')
    ylabels=np.load(D/'yuheng_progress_target.npz')['all']
    _,pred=vjepa2_ac_vit_giant(pretrained=False); st=torch.load('/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_alltarget_euler_best.pt',map_location='cpu',weights_only=False); pred.load_state_dict(_clean_backbone_key(st),strict=True); pred=pred.cuda().to(torch.bfloat16).eval()
    yh=PHead(); yh.load_state_dict(torch.load(D/args.head,map_location='cpu',weights_only=False)); yh=yh.cuda().eval(); ywrap=Wrap(yh).cuda().eval()
    gh=P.Head(); gh.load_state_dict(torch.load(D/'reward_head_holdout_ext.pt',map_location='cpu',weights_only=False)); gh=gh.cuda().eval()
    rng=np.random.default_rng(0); out={}
    for H in [1,2,4]:
        ids=np.array([i for i in range(len(S)-H) if ep[i] in range(423,433) and ep[i+H]==ep[i]])
        ids=np.sort(rng.choice(ids,128,replace=False))
        z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float(); z0n=F.layer_norm(z0,(1408,)); a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV); s=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
        scores_y=[];scores_g=[]; ytrue=[]
        for kind in ['true','zero','neg','swap']+['rand']*4:
            if kind=='true': ac=a
            elif kind=='zero': ac=torch.zeros_like(a)
            elif kind=='neg': ac=-a
            elif kind=='swap': ac=a.flip(1) if H>1 else -a
            else:
                o=rng.integers(0,len(S)-H,size=len(ids)); ac=torch.stack([torch.from_numpy(A[o+h]) for h in range(H)],1).to(DEV)
            pj=P.rollout(pred,z0n,s[:,0],ac)
            sy=P.score_head(ywrap,pj); sg=P.score_head(gh,pj)
            scores_y.append(sy[:,1]); scores_g.append(sg[:,1])
        # prediction of Yuheng progress after true action vs real future label
        sy=torch.stack(scores_y,1); sg=torch.stack(scores_g,1)
        yt=torch.from_numpy(ylabels[ids+H]).to(DEV).float()
        ry=(sy.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1)
        rg=(sg[:,1] if False else sg.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1) if False else None
        # score_g: only phase column; candidate order is last dim 0..7; sg shape B,K? We stacked phase only -> [B,K]
        # above sg is already [B,K] because we appended sy[:,1] not full.
        rg=(sg.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1)
        out[str(H)]=dict(n=len(ids),yuheng_head_mae=float((sy[:,0]-yt).abs().mean()),yuheng_head_corr=float(np.corrcoef(sy[:,0].cpu().numpy(),yt.cpu().numpy())[0,1]),yuheng_rank_top1=float((ry==1).float().mean()),yuheng_rank_mean=float(ry.mean()),glow_rank_top1=float((rg==1).float().mean()),glow_rank_mean=float(rg.mean()))
        print(H,json.dumps(out[str(H)]),flush=True)
    (D/args.out).write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
