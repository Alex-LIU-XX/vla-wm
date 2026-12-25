import argparse,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from pathlib import Path
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');DEV='cuda'
class QHead(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,512),nn.LayerNorm(512),nn.SiLU(),nn.Dropout(0.15),nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(0.1),nn.Linear(256,1))
    def forward(self,x): return self.net(x)[:,0]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=3000); args=ap.parse_args()
    meta=np.load(D/'meta_arrays.npz');S,A,ep,task=meta['state'],meta['action_droid'],meta['episode'],meta['task']
    X=np.load(D/'pooled_ext_meanmax.npy',mmap_mode='r'); yprog=np.load(D/'yuheng_progress_target.npz')['all']
    torch.manual_seed(0); rng=np.random.default_rng(0); out={}
    for H in [1,2,4]:
        rows=np.array([i for i in range(len(S)-H) if task[i]==9 and ep[i+H]==ep[i] and ep[i]<=422])
        feat=[];a=[];s=[];y=[]
        for i in rows:
            feat.append(np.asarray(X[i],np.float32)); a.append(A[i:i+H].reshape(-1)); s.append(S[i]); y.append(yprog[i+H])
        feat=np.stack(feat);a=np.stack(a);s=np.stack(s);y=np.array(y,np.float32)
        x=np.concatenate([feat,a,s],1)
        test_rows=np.array([i for i in range(len(S)-H) if task[i]==9 and ep[i+H]==ep[i] and ep[i]>=423])
        print('H',H,'train',len(rows),'test',len(test_rows),'dim',x.shape[1],flush=True)
        model=QHead(x.shape[1]).cuda(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
        Xt=torch.tensor(x).cuda(); Yt=torch.tensor(y).cuda()
        for step in range(args.steps):
            idx=torch.randint(0,len(Xt),(256,),device='cuda'); loss=F.mse_loss(model(Xt[idx]),Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            # test action ranking
            ids=np.sort(rng.choice(test_rows,128,replace=False)); B=len(ids)
            f=torch.from_numpy(np.asarray(X[ids])).float().cuda(); st=torch.from_numpy(S[ids]).float().cuda()
            a=torch.stack([torch.from_numpy(A[ids+h]) for h in range(H)],1).cuda()
            scores=[]
            for kind in ['true','zero','neg','swap']+['rand']*4:
                if kind=='true': ac=a
                elif kind=='zero': ac=torch.zeros_like(a)
                elif kind=='neg': ac=-a
                elif kind=='swap': ac=a.flip(1) if H>1 else -a
                else:
                    o=rng.integers(0,len(S)-H,size=B); ac=torch.stack([torch.from_numpy(A[o+h]) for h in range(H)],1).cuda()
                xx=torch.cat([f,ac.reshape(B,-1),st],1); scores.append(model(xx))
            sc=torch.stack(scores,1); r=(sc.argsort(1,descending=True)==0).nonzero()[:,1].float().add(1)
            # MAE true action vs label
            true_pred=sc[:,0]; yt=torch.from_numpy(yprog[ids+H]).float().cuda()
            out[str(H)]=dict(n_train=len(rows),n_test=B,mse=float(loss),mae_true=float((true_pred-yt).abs().mean()),corr_true=float(np.corrcoef(true_pred.cpu().numpy(),yt.cpu().numpy())[0,1]),rank_top1=float((r==1).float().mean()),rank_mean=float(r.mean()))
        torch.save(model.state_dict(),D/f'yuheng_qhead_h{H}.pt')
        print('DONE',H,json.dumps(out[str(H)]),flush=True)
    (D/'yuheng_qhead_metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
