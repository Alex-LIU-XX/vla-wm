import sys,json,glob
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); M=np.load(D/'meta_arrays.npz'); ep=M['episode']; ext=np.load(D/'frames_ext_256.npy',mmap_mode='r'); wr=np.load(D/'frames_wrist_256.npy',mmap_mode='r')
demo=np.where(ep==383)[0]; key_idx=[0,3,6,9,12,15]; rprog=[k/5 for k in range(6)]
rext=[Image.fromarray(np.asarray(ext[demo[k]])) for k in key_idx]; rwr=[Image.fromarray(np.asarray(wr[demo[k]])) for k in key_idx]
rows=[json.loads(l) for l in open('/root/workspace/wm_robust_vla/results/eval_plus_goal37/base_ar20k_finalobs/libero_goal/episodes.jsonl')]
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
qext=[];qwr=[];names=[];succ=[]
for r in rows:
 tid=r['task_id']; z=np.load(f'/root/workspace/wm_robust_vla/results/eval_plus_goal37/base_ar20k_finalobs/final_obs/{tid}.npz')
 qext.append(Image.fromarray(z['ext'])); qwr.append(Image.fromarray(z['wrist'])); names.append(tid); succ.append(bool(z['success']))
se=model.predict_progress('turn on the stove',rext,rprog,qext,batch_size=4)
sw=model.predict_progress('turn on the stove',rwr,rprog,qwr,batch_size=4)
# composite
qc=[Image.fromarray(np.concatenate([np.asarray(a),np.asarray(b)],1)) for a,b in zip(qext,qwr)]
rc=[Image.fromarray(np.concatenate([np.asarray(a),np.asarray(b)],1)) for a,b in zip(rext,rwr)]
sc=model.predict_progress('turn on the stove',rc,rprog,qc,batch_size=4)
out=[dict(task_id=t,success=s,ext=float(e),wrist=float(w),combo=float(c)) for t,s,e,w,c in zip(names,succ,se,sw,sc)]
def stats(key):
 p=np.array([o[key] for o in out]); y=np.array([o['success'] for o in out]); pos=p[y]; neg=p[~y]
 auc=float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean()) if len(pos) and len(neg) else None
 return dict(mean_success=float(pos.mean()) if len(pos) else None,mean_fail=float(neg.mean()) if len(neg) else None,auc=auc)
res=dict(items=out,ext=stats('ext'),wrist=stats('wrist'),combo=stats('combo'))
json.dump(res,open(D/'yuheng_eval17_metrics.json','w'),indent=2)
print(json.dumps({k:v for k,v in res.items() if k!='items'},indent=2)); print(json.dumps(out,indent=2))
