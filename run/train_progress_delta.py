"""Learn progress delta from latent transitions: (z_t,z_t+H)->phase delta."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
ROOT=Path('/root/workspace/wm_robust_vla'); sys.path.insert(0,str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key,vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');DEV='cuda'
# reuse helper funcs from eval_latent_planner
sys.path.insert(0,str(ROOT/'run')); import eval_latent_planner as P

class DHead(nn.Module):
    def __init__(self,d=1408,hid=512):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d*3,hid),nn.LayerNorm(hid),nn.SiLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.LayerNorm(hid//2),nn.SiLU(),nn.Linear(hid//2,1))
    def forward(self,z0,z1):
        f=torch.cat([z0.mean(1),z1.mean(1),(z1-z0).mean(1)],1); return self.net(f)[:,0]

def load_models():
    _,pred=vjepa2_ac_vit_giant(pretrained=False); st=torch.load('/mnt/data/wm_robust_vla_weights/jepa_ac_finetune/onestep_demo383_500b_best.pt',map_location='cpu',weights_only=False); pred.load_state_dict(_clean_backbone_key(st),strict=True); pred=pred.cuda().to(torch.bfloat16).eval()
    return pred

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--horizons',default='1,2,4'); args=ap.parse_args()
    meta=np.load(D/'meta_arrays.npz');S,A,ep,task=meta['state'],meta['action_droid'],meta['episode'],meta['task'];feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r');frames=np.load(D/'frames_ext_256.npy',mmap_mode='r')
    succ,phase=P.glow_counts(ep,task,frames)
    pred=load_models(); torch.manual_seed(0); rng=np.random.default_rng(0)
    tr_e=set(range(383,408)); te_e=set(range(408,433))
    out={}
    for H in [int(x) for x in args.horizons.split(',')]:
        # all target starts, true and predicted transitions
        rows=[]
        for i in range(len(S)-H):
            if task[i]!=9 or ep[i+H]!=ep[i] or ep[i] not in tr_e: continue
            rows.append(i)
        X0=[];X1=[];Y=[];PZ=[]
        for j in range(0,len(rows),64):
            ids=np.array(rows[j:j+64]); B=len(ids)
            z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float(); z0n=F.layer_norm(z0,(z0.size(-1),))
            z1=torch.from_numpy(np.asarray(feats[ids+H])).to(DEV).float(); z1n=F.layer_norm(z1,(z1.size(-1),))
            a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV); s=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
            zp=P.rollout(pred,z0n,s[:,0],a)
            X0.append(z0n.cpu());X1.append(z1n.cpu());Y.append((phase[ids+H]-phase[ids]).tolist());PZ.append(zp.cpu())
        X0=torch.cat(X0);X1=torch.cat(X1);Y=torch.tensor(np.concatenate(Y),dtype=torch.float32);PZ=torch.cat(PZ)
        # classifier: train on true and predicted transitions
        head=DHead().cuda(); opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-3)
        for step in range(3000):
            idx=torch.randint(0,len(X0),(min(128,len(X0)),))
            use_pred=step%2==0
            z0=X0[idx].cuda(); z1=(PZ[idx] if use_pred else X1[idx]).cuda()
            loss=F.mse_loss(head(z0,z1),Y[idx].cuda())
            opt.zero_grad(); loss.backward(); opt.step()
            if step%1000==0: print('H',H,'step',step,'loss',loss.item(),flush=True)
        head.eval()
        with torch.no_grad():
            yt=head(X0.cuda(),X1.cuda()).cpu(); yp=head(X0.cuda(),PZ.cuda()).cpu()
            # test true transitions and candidate ranking
            ids=np.array([i for i in range(len(S)-H) if task[i]==9 and ep[i+H]==ep[i] and ep[i] in te_e])
            if len(ids)>256: ids=np.sort(rng.choice(ids,256,replace=False))
            z0=torch.from_numpy(np.asarray(feats[ids])).to(DEV).float(); z0n=F.layer_norm(z0,(z0.size(-1),))
            a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).to(DEV); s=torch.stack([torch.from_numpy(S[ids+h]) for h in range(H)],1).to(DEV)
            scores=[]
            for kind in ['true','zero','neg','swap']+['rand']*4:
                if kind=='true': ac=a
                elif kind=='zero': ac=torch.zeros_like(a)
                elif kind=='neg': ac=-a
                elif kind=='swap': ac=a.flip(1) if H>1 else -a
                else:
                    other=rng.integers(0,len(S)-H,size=len(ids)); ac=torch.stack([torch.from_numpy(A[other+h]) for h in range(H)],1).to(DEV)
                zpj=P.rollout(pred,z0n,s[:,0],ac); scores.append(head(z0n,zpj))
            st=torch.stack(scores,1)
            ranks=(st.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1).cpu().numpy()
            out[str(H)]=dict(n=int(len(X0)),train_corr=float(np.corrcoef(yt.numpy(),Y.numpy())[0,1]) if len(X0)>2 else None, predicted_true_corr=float(np.corrcoef(yp.numpy(),Y.numpy())[0,1]) if len(X0)>2 else None, test_rank_top1=float(np.mean(ranks==1)),test_rank_mean=float(np.mean(ranks)))
        print('finished H',H,json.dumps(out[str(H)]),flush=True)
    (D/'progress_delta_metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
