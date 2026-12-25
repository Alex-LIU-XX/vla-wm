import sys,json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT=Path('/root/workspace/wm_robust_vla'); sys.path.insert(0,str(ROOT/'src/vjepa2_code'))
from src.hub.backbones import _clean_backbone_key,vjepa2_ac_vit_giant
import src.models.utils.modules as _vj_mod
_orig=_vj_mod.rotate_queries_or_keys; _vj_mod.rotate_queries_or_keys=lambda x,pos:_orig(x,pos.to(x.dtype))
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac');DEV='cuda'
sys.path.insert(0,str(ROOT/'run')); from train_latent_reward_heads import Head
rows=[json.loads(l) for l in open('/root/workspace/wm_robust_vla/results/eval_plus_goal37/base_ar20k_finalobs/libero_goal/episodes.jsonl')]
# load images 256
ims=[]; labels=[]
for r in rows:
 z=np.load(f"/root/workspace/wm_robust_vla/results/eval_plus_goal37/base_ar20k_finalobs/final_obs/{r['task_id']}.npz"); ims.append(z['ext']); labels.append(bool(z['success']))
x=torch.from_numpy(np.stack(ims)).cuda().float().permute(0,3,1,2)/255.
x=(x-torch.tensor([0.485,0.456,0.406],device=DEV)[None,:,None,None])/torch.tensor([0.229,0.224,0.225],device=DEV)[None,:,None,None]
x=x.unsqueeze(2).repeat(1,1,2,1,1)
enc,_=vjepa2_ac_vit_giant(pretrained=False); st=torch.load('/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt',map_location='cpu',weights_only=False); enc.load_state_dict(_clean_backbone_key(st['encoder']),strict=True); enc=enc.cuda().to(torch.bfloat16).eval()
with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16): f=enc(x).float()
f=f/(f.norm(dim=-1,keepdim=True)+1e-6); feat=torch.cat([f.mean(1),f.max(1).values],1)
head=Head(); head.load_state_dict(torch.load(D/'reward_head_holdout_ext.pt',map_location='cpu',weights_only=False)); head=head.cuda().eval()
with torch.no_grad(): out=head(feat); prob=out[:,0].sigmoid().cpu().numpy()
y=np.array(labels); pos=prob[y]; neg=prob[~y]
auc=float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean())
res=dict(n=len(y),pos=int(y.sum()),mean_success=float(pos.mean()),mean_fail=float(neg.mean()),auc=auc,probs=[float(v) for v in prob],labels=labels)
json.dump(res,open(D/'glow_success_eval17_metrics.json','w'),indent=2)
print(json.dumps({k:v for k,v in res.items() if k not in ('probs','labels')},indent=2))
