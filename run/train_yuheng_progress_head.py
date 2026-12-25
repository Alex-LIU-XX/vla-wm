import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); DEV='cuda'
class PHead(nn.Module):
    def __init__(self,nin=2816,hidden=512):
        super().__init__(); self.net=nn.Sequential(nn.Linear(nin,hidden),nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(0.15),nn.Linear(hidden,hidden//2),nn.LayerNorm(hidden//2),nn.SiLU(),nn.Dropout(0.1),nn.Linear(hidden//2,1))
    def forward(self,x): return self.net(x)[:,0]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=3000); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--out',default='yuheng_progress_head_real.pt'); ap.add_argument('--features',default='pooled_ext_meanmax.npy'); args=ap.parse_args()
    torch.manual_seed(args.seed)
    meta=np.load(D/'meta_arrays.npz'); ep=meta['episode']; task=meta['task']
    prog=np.load(D/'yuheng_progress_target.npz')['all'].astype(np.float32)
    X=np.load(D/args.features,mmap_mode='r')
    valid=(task==9)&~np.isnan(prog)
    tr=valid&(ep<=422); te=valid&(ep>=423)&(ep<=432)
    print('frames train/test',int(tr.sum()),int(te.sum()),flush=True)
    Xtr=torch.tensor(np.asarray(X[tr])).cuda(); ytr=torch.tensor(prog[tr]).cuda()
    Xte=torch.tensor(np.asarray(X[te])).cuda(); yte=torch.tensor(prog[te]).cuda()
    model=PHead().cuda(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    for step in range(args.steps):
        idx=torch.randint(0,len(Xtr),(256,),device='cuda')
        loss=F.mse_loss(model(Xtr[idx]),ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step%500==0: print(step,float(loss),flush=True)
    model.eval()
    with torch.no_grad():
        pred=model(Xte)
        mae=(pred-yte).abs().mean().item(); rmse=((pred-yte)**2).mean().sqrt().item(); corr=float(np.corrcoef(pred.cpu().numpy(),yte.cpu().numpy())[0,1])
    torch.save(model.state_dict(), D/args.out)
    res=dict(mae=mae,rmse=rmse,corr=corr,train=int(tr.sum()),test=int(te.sum()),steps=args.steps,seed=args.seed)
    (D/(args.out.replace('.pt','_metrics.json'))).write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__': main()
