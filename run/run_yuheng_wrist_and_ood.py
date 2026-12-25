import sys,glob,json,time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); M=np.load(D/'meta_arrays.npz'); ep=M['episode']; task=M['task']; fr=np.load(D/'frames_wrist_256.npy',mmap_mode='r')
demo=np.where(ep==383)[0]; key_idx=[0,3,6,9,12,15]; refs=[Image.fromarray(np.asarray(fr[demo[k]])) for k in key_idx]; rprog=[k/(len(key_idx)-1) for k in range(len(key_idx))]
ids=np.where(task==9)[0]; print('target wrist frames',len(ids),flush=True)
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
t0=time.time(); scores=[]
for j in range(0,len(ids),4):
    batch=[Image.fromarray(np.asarray(fr[i])) for i in ids[j:j+4]]
    scores.extend(model.predict_progress('turn on the stove',refs,rprog,batch,batch_size=4))
arr=np.full(len(ep),np.nan,np.float32); arr[ids]=np.array(scores,np.float32)
np.savez(D/'yuheng_progress_target_wrist.npz',idx=ids,progress=arr[ids],all=arr,keyframes=key_idx)
print('target wrist done',round(time.time()-t0,1),flush=True)
# recovery final wrist frames (from 512 rgb videos stored in npz)
files=sorted(glob.glob('/root/workspace/wm_robust_vla/data/random_recovery/*.npz'))+sorted(glob.glob('/root/workspace/wm_robust_vla/data/coverage_recovery/*.npz'))
q=[]; names=[]
for f in files:
    try: z=np.load(f,allow_pickle=True); _=z['images']
    except Exception: continue
    q.append(Image.fromarray(z['images'][-1,1]).resize((256,256),Image.BILINEAR)); names.append(Path(f).name)
sc=model.predict_progress('turn on the stove',refs,rprog,q,batch_size=4)
json.dump(dict(files=names,progress=sc,mean=float(np.mean(sc)),min=float(np.min(sc)),max=float(np.max(sc))),open(D/'yuheng_recovery_wrist_metrics.json','w'),indent=2)
print('recovery wrist',len(sc),'mean',float(np.mean(sc)),'min',float(np.min(sc)),flush=True)
