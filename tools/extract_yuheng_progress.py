import sys, json, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac')
M=np.load(D/'meta_arrays.npz'); ep=M['episode']; task=M['task']; fr=np.load(D/'frames_ext_256.npy',mmap_mode='r')
demo=np.where(ep==383)[0]; key_idx=[0,3,6,9,12,15]
refs=[Image.fromarray(np.asarray(fr[demo[k]])) for k in key_idx]
rprog=[k/(len(key_idx)-1) for k in range(len(key_idx))]
ids=np.where(task==9)[0]
print('target frames',len(ids),flush=True)
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
t0=time.time(); scores=[]
for j in range(0,len(ids),4):
    batch=[Image.fromarray(np.asarray(fr[i])) for i in ids[j:j+4]]
    sc=model.predict_progress('turn on the stove',refs,rprog,batch,batch_size=4)
    scores.extend(sc)
    if j%120==0: print(j,len(ids),round(time.time()-t0,1),flush=True)
arr=np.full(len(ep),np.nan,np.float32); arr[ids]=np.array(scores,np.float32)
np.savez(D/'yuheng_progress_target.npz', idx=ids, progress=arr[ids], all=arr, keyframes=key_idx)
print('saved',len(ids),'sec',round(time.time()-t0,1),flush=True)
