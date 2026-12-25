import sys,glob,json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/mnt/data/yuheng_deps'); sys.path.insert(0,'/root/workspace/Yuheng')
from yuheng import Yuheng
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); M=np.load(D/'meta_arrays.npz'); ep=M['episode']; task=M['task']
ext=np.load(D/'frames_ext_256.npy',mmap_mode='r'); wr=np.load(D/'frames_wrist_256.npy',mmap_mode='r')
demo=np.where(ep==383)[0]
def combo(i): return Image.fromarray(np.concatenate([np.asarray(ext[i]),np.asarray(wr[i])],1))
# test several ref configurations
configs={'ext_2':('ext',[0,15]),'wrist_2':('wrist',[0,15]),'combo_2':('combo',[0,15]),'combo_6':('combo',[0,3,6,9,12,15])}
model=Yuheng('4b',weights_dir='/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B',device='cuda:0')
# recovery final queries
files=sorted(glob.glob('/root/workspace/wm_robust_vla/data/random_recovery/*.npz'))+sorted(glob.glob('/root/workspace/wm_robust_vla/data/coverage_recovery/*.npz'))
qext=[]; qwr=[]; names=[]
for f in files:
 try:z=np.load(f,allow_pickle=True); _=z['images']
 except: continue
 qext.append(Image.fromarray(z['images'][-1,0]).resize((256,256),Image.BILINEAR)); qwr.append(Image.fromarray(z['images'][-1,1]).resize((256,256),Image.BILINEAR)); names.append(Path(f).name)
qcombo=[Image.fromarray(np.concatenate([np.asarray(a),np.asarray(b)],1)) for a,b in zip(qext,qwr)]
# target episode queries (some)
tq=[]; tnames=[]
for e in [383,384,400,432]:
 ids=np.where(ep==e)[0]
 for j in range(0,len(ids),4):
  tq.append(combo(ids[j])); tnames.append((e,j))
out={}
for name,(cam,idx) in configs.items():
 if cam=='ext': refs=[Image.fromarray(np.asarray(ext[demo[k]])) for k in idx]
 elif cam=='wrist': refs=[Image.fromarray(np.asarray(wr[demo[k]])) for k in idx]
 else: refs=[combo(demo[k]) for k in idx]
 rprog=[k/(len(idx)-1) for k in range(len(idx))]
 if cam=='ext': qr=qext
 elif cam=='wrist': qr=qwr
 else: qr=qcombo
 sc=model.predict_progress('turn on the stove',refs,rprog,qr,batch_size=4)
 out[name]=dict(mean=float(np.mean(sc)),min=float(np.min(sc)),max=float(np.max(sc)),scores=sc)
 print(name,'recovery final mean/min/max',round(np.mean(sc),3),round(np.min(sc),3),round(np.max(sc),3),flush=True)
 # target final / start samples via combo config? use same cam refs and queries
 if cam=='combo':
  tsc=model.predict_progress('turn on the stove',refs,rprog,tq,batch_size=4)
  out[name]['target_samples']=[dict(ep=e,t=j,score=float(s)) for (e,j),s in zip(tnames,tsc)]
  print(name,'target sample mean',float(np.mean(tsc)),flush=True)
json.dump(out,open(D/'yuheng_composite_metrics.json','w'),indent=2)
