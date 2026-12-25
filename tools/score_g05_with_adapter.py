#!/usr/bin/env python3
"""Score G0.5 branches using raw actions mapped through the demo-trained adapter."""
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
from prepare_task9_v31_data import state7_from_state8  # noqa: E402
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
    ck=torch.load(BASE/'action_adapter_demo.pt',map_location='cpu',weights_only=False)
    adapter=Adapter().to(DEV); adapter.load_state_dict(ck['state_dict']); adapter.eval()
    raw=np.load(BASE/'branches/branch_actions.npy').reshape(-1,10,7).astype(np.float32)
    s8=np.load(BASE/'branches/branch_states8.npy'); s7=state7_from_state8(s8)
    start=s7[:,:,0].reshape(-1,7).astype(np.float32)
    p=np.asarray(raw); s=np.asarray(start)
    pn=(p-np.asarray(ck['a_mean'],np.float32))/np.asarray(ck['a_std'],np.float32)
    sn=(s-np.asarray(ck['s_mean'],np.float32))/np.asarray(ck['s_std'],np.float32)
    with torch.no_grad():
        pred_n=adapter(torch.from_numpy(pn).to(DEV),torch.from_numpy(sn).to(DEV)).cpu().numpy()
    pred=pred_n*dstd+dmean
    # world model inputs
    feats=np.load(BASE/'branches/features_ext_2ac.npy').reshape(len(s8),3,11,256,1408)
    F0=torch.from_numpy(np.asarray(feats[:,:,0])).to(DEV).float()  # P,3,256,1408
    S=torch.from_numpy(s7[:,:,0].astype(np.float32)).to(DEV)
    q=np.load(BASE/'branches/branch_qpos.npy').astype(np.float32); q1=q[:,:,-1]; q0=q[:,:,0]
    spread=q1.max(1)-q1.min(1); keep=spread>0.05
    Araw=torch.from_numpy(pred.reshape(len(s8),3,10,7)).to(DEV).float()
    Anorm=torch.from_numpy(((pred.reshape(len(s8),3,10,7)-dmean)/dstd)).to(DEV).float()
    out={}
    for name,ckpt in MODELS.items():
        print('scoring',name,flush=True)
        enc,base_model=vjepa2_ac_vit_giant(pretrained=False); del enc
        model=ACValuePredictorV31(base_model).to(DEV)
        sd=torch.load(ckpt,map_location='cpu',weights_only=False)
        if isinstance(sd,dict) and 'state_dict' in sd: sd=sd['state_dict']
        model.load_state_dict(sd,strict=False); model.eval()
        p0all=[]; p1all=[]
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            for pi in range(len(s8)):
                pp0=[]; pp1=[]
                for b in range(3):
                    z=model.encode(F0[pi,b:b+1],S[pi,b:b+1])
                    _,outs=model.rollout(z,[Araw[pi,b:b+1]],[Anorm[pi,b:b+1]],torch.tensor([10],device=DEV))
                    pp0.append(float(model.process(z).view(-1)[0])); pp1.append(float(outs[0]['value_next'].view(-1)[0]))
                p0all.append(pp0); p1all.append(pp1)
        p0=np.asarray(p0all); p1=np.asarray(p1all)
        t=[top1(q1[i],p1[i]) for i in range(len(p1)) if keep[i]]
        pw=[pairwise(q1[i],p1[i]) for i in range(len(p1)) if keep[i]]
        from scipy.stats import spearmanr
        rho=float(spearmanr((p1[keep]-p0[keep]).reshape(-1),(q1[keep]-q0[keep]).reshape(-1)).correlation)
        out[name]={'top1':float(np.mean(t)),'pairwise':float(sum(a for a,_ in pw)/sum(b for _,b in pw)),'spearman_delta':rho,
                   'p1':p1.tolist(),'q1':q1.tolist()}
        print(name,json.dumps({k:v for k,v in out[name].items() if k not in ('p1','q1')},indent=2),flush=True)
        del model; torch.cuda.empty_cache()
    (BASE/'adapter_scoring_results.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__': main()
