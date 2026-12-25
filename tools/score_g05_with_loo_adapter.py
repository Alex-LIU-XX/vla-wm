#!/usr/bin/env python3
"""Score G0.5 branches with G0.5-specific LOO raw-action adapters."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code")); sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
from prepare_task9_v31_data import state7_from_state8, action_delta_arrays  # noqa: E402
from train_g05_action_adapter import Adapter  # noqa: E402

DEV = "cuda"; BASE = ROOT / "results/g05_task9_action_scoring"
META = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta.json")
MODELS = {
    "A": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_algo_seed0_best.pt",
    "C2": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_dev_seed0_last.pt",
    "C6": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_centered_dev_seed0_last.pt",
}


def top1(a,b): return float(np.argmax(a)==np.argmax(b))
def pairwise(true,pred):
    ok=n=0
    for i in range(len(true)):
        for j in range(i+1,len(true)):
            if abs(true[i]-true[j])<1e-4: continue
            n+=1; ok+=((true[i]>true[j])==(pred[i]>pred[j]))
    return ok,n

def main():
    meta=json.loads(META.read_text()); dmean=np.asarray(meta['action_mean'],np.float32); dstd=np.asarray(meta['action_std'],np.float32)
    raw=np.load(BASE/'branches/branch_actions.npy')  # P,3,10,7
    s8=np.load(BASE/'branches/branch_states8.npy'); s7=state7_from_state8(s8)  # P,3,11,7
    q=np.load(BASE/'branches/branch_qpos.npy').astype(np.float32); q1=q[:,:,-1]; q0=q[:,:,0]
    bm=json.loads((BASE/'branches/meta.json').read_text()); branches=bm['branches']
    P=len(raw)
    # LOO adapter predictions, branch-specific
    pred_delta=np.zeros_like(raw.reshape(-1,10,7),np.float32)
    adapters={}
    for tid in [577,578,580]:
        ck=torch.load(BASE/f'action_adapter_g05_loo{tid}.pt',map_location='cpu',weights_only=False)
        a=Adapter(hidden=128).to(DEV); a.load_state_dict(ck['state_dict']); a.eval()
        adapters[tid]=(a,ck)
    rows=[]
    for pi in range(P):
        tid=int(branches[pi*3]['task_id'])
        a,ck=adapters[tid]
        for b in range(3):
            pn=(raw[pi,b]-np.asarray(ck['a_mean'],np.float32))/np.asarray(ck['a_std'],np.float32)
            sn=(s7[pi,b,0]-np.asarray(ck['s_mean'],np.float32))/np.asarray(ck['s_std'],np.float32)
            with torch.no_grad():
                y=a(torch.from_numpy(pn[None]).to(DEV),torch.from_numpy(sn[None]).to(DEV)).cpu().numpy()[0]
            pred_delta[(pi*3+b)]=y*dstd+dmean
    # delta quality vs actual branch delta
    actual=action_delta_arrays(s7).reshape(-1,10,7)
    ss_res=((actual-pred_delta)**2).sum((0,1)); ss_tot=((actual-actual.mean((0,1)))**2).sum((0,1))
    rr=(1-ss_res/ss_tot).astype(np.float32)
    print('branch delta R2',rr.round(3),'mean',float(rr.mean()),'MAE',float(np.abs(actual-pred_delta).mean()))
    # world model scoring
    feats=np.load(BASE/'branches/features_ext_2ac.npy').reshape(P,3,11,256,1408)
    F0=torch.from_numpy(np.asarray(feats[:,:,0])).to(DEV).float(); S=torch.from_numpy(s7[:,:,0].astype(np.float32)).to(DEV)
    Araw=torch.from_numpy(pred_delta.reshape(P,3,10,7)).to(DEV).float()
    Anorm=torch.from_numpy(((pred_delta.reshape(P,3,10,7)-dmean)/dstd)).to(DEV).float()
    spread=q1.max(1)-q1.min(1); keep=spread>0.05
    out={'adapter_delta_r2':rr.tolist(),'adapter_delta_r2_mean':float(rr.mean()),'models':{}}
    for name,ckpt in MODELS.items():
        print('scoring',name,flush=True)
        enc,base_model=vjepa2_ac_vit_giant(pretrained=False); del enc
        model=ACValuePredictorV31(base_model).to(DEV)
        sd=torch.load(ckpt,map_location='cpu',weights_only=False)
        if isinstance(sd,dict) and 'state_dict' in sd: sd=sd['state_dict']
        model.load_state_dict(sd,strict=False); model.eval()
        p0all=[];p1all=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for pi in range(P):
                pp0=[];pp1=[]
                for b in range(3):
                    z=model.encode(F0[pi,b:b+1],S[pi,b:b+1])
                    _,outs=model.rollout(z,[Araw[pi,b:b+1]],[Anorm[pi,b:b+1]],torch.tensor([10],device=DEV))
                    pp0.append(float(model.process(z).view(-1)[0])); pp1.append(float(outs[0]['value_next'].view(-1)[0]))
                p0all.append(pp0);p1all.append(pp1)
        p0=np.asarray(p0all);p1=np.asarray(p1all)
        t=[top1(q1[i],p1[i]) for i in range(P) if keep[i]]
        pw=[pairwise(q1[i],p1[i]) for i in range(P) if keep[i]]
        from scipy.stats import spearmanr
        rho=float(spearmanr((p1[keep]-p0[keep]).reshape(-1),(q1[keep]-q0[keep]).reshape(-1)).correlation)
        out['models'][name]={'top1':float(np.mean(t)),'pairwise':float(sum(a for a,_ in pw)/sum(b for _,b in pw)),'spearman_delta':rho}
        print(name,json.dumps(out['models'][name],indent=2),flush=True)
        del model; torch.cuda.empty_cache()
    (BASE/'loo_adapter_scoring_results.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__': main()
