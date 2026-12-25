import os, sys, json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac')
M=np.load(D/'meta_arrays.npz'); ep=M['episode']; task=M['task']; fr=np.load(D/'frames_ext_256.npy',mmap_mode='r')
refs_idx={'even':[0,3,6,9,12,15],'semantic':[0,4,8,11,13,15]}
query_eps=[383,384,400,432]
imgs={}
def get(i):
    if i not in imgs: imgs[i]=Image.fromarray(np.asarray(fr[i]))
    return imgs[i]
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
demo=np.where(ep==383)[0]
out={}
for rname,idx in refs_idx.items():
    ri=[demo[k] for k in idx]; refimg=[get(i) for i in ri]; rprog=[k/(len(idx)-1) for k in range(len(idx))]
    for e in query_eps:
        ids=np.where(ep==e)[0]; q=[get(i) for i in ids]
        sc=model.predict_progress('turn on the stove',refimg,rprog,q,batch_size=4)
        out[f'{rname}_ep{e}']=sc
        print(rname,e,'start/mid/end',round(sc[0],3),round(sc[len(sc)//2],3),round(sc[-1],3),'mono?',sc,flush=True)
json.dump(out,open(D/'yuheng_probe.json','w'),indent=2)
