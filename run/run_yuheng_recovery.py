import sys,glob,json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); M=np.load(D/'meta_arrays.npz'); ep=M['episode']; fr=np.load(D/'frames_ext_256.npy',mmap_mode='r'); demo=np.where(ep==383)[0]
key_idx=[0,3,6,9,12,15]; refs=[Image.fromarray(np.asarray(fr[demo[k]])) for k in key_idx]; rprog=[k/(len(key_idx)-1) for k in range(len(key_idx))]
files=sorted(glob.glob('/root/workspace/wm_robust_vla/data/random_recovery/*.npz'))+sorted(glob.glob('/root/workspace/wm_robust_vla/data/coverage_recovery/*.npz'))
queries=[]; names=[]; success=[]; starts=[]
for f in files:
 try:
  z=np.load(f,allow_pickle=True); _=z['images']
 except Exception as e:
  print('skip',f,e); continue
 q=Image.fromarray(z['images'][-1,0]).resize((256,256),Image.BILINEAR)
 s=Image.fromarray(z['images'][0,0]).resize((256,256),Image.BILINEAR)
 queries.append(q); starts.append(s); names.append(Path(f).name); success.append(bool(z['success']))
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
# batch just final
end=model.predict_progress('turn on the stove',refs,rprog,queries,batch_size=4)
# batch starts
ini=model.predict_progress('turn on the stove',refs,rprog,starts,batch_size=4)
res=[dict(file=n,success=s,start=float(a),end=float(b)) for n,s,a,b in zip(names,success,ini,end)]
res=dict(items=res,mean_start=float(np.mean(ini)),mean_end=float(np.mean(end)),min_end=float(np.min(end)),n=len(end))
json.dump(res,open(D/'yuheng_recovery_metrics.json','w'),indent=2)
print(json.dumps({k:v for k,v in res.items() if k!='items'},indent=2)); print(json.dumps(res['items'],indent=2)[:1000])
