import sys,glob,json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); M=np.load(D/'meta_arrays.npz'); ep=M['episode']; fr=np.load(D/'frames_ext_256.npy',mmap_mode='r'); demo=np.where(ep==383)[0]
key_idx=[0,3,6,9,12,15]; refs=[Image.fromarray(np.asarray(fr[demo[k]])) for k in key_idx]; rprog=[k/(len(key_idx)-1) for k in range(len(key_idx))]
files=sorted(glob.glob('/root/workspace/wm_robust_vla/data/random_recovery/*.npz'))+sorted(glob.glob('/root/workspace/wm_robust_vla/data/coverage_recovery/*.npz'))
q=[]; q0=[]; names=[]
for f in files:
 try:z=np.load(f,allow_pickle=True); _=z['images']
 except: continue
 im=Image.fromarray(z['images'][-1,0]).resize((256,256),Image.BILINEAR)
 q.append(im.rotate(180)); q0.append(im); names.append(Path(f).name)
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
s0=model.predict_progress('turn on the stove',refs,rprog,q0,batch_size=4)
s1=model.predict_progress('turn on the stove',refs,rprog,q,batch_size=4)
print('raw mean',float(np.mean(s0)),'flip180 mean',float(np.mean(s1)),'flip min/max',float(np.min(s1)),float(np.max(s1)),flush=True)
json.dump(dict(names=names,raw=s0,flip=s1),open(D/'yuheng_recovery_flip_metrics.json','w'),indent=2)
