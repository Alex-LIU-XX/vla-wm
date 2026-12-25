import glob, time
from pathlib import Path
import numpy as np, torch, av, timm
import pyarrow.parquet as pq
from torch.nn.functional import interpolate
torch.set_num_threads(4)
root=Path('/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot')
# data
d=pq.read_table(root/'data/chunk-000/file-000.parquet').to_pandas()
N=len(d)
print('rows',N)
m=timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m',pretrained=True,num_classes=0,img_size=224).eval().cuda()
mean=torch.tensor([0.485,0.456,0.406])[None,:,None,None].cuda(); std=torch.tensor([0.229,0.224,0.225])[None,:,None,None].cuda()
def extract(cam):
    files=sorted(glob.glob(str(root/f'videos/observation.images.{cam}/chunk-000/*.mp4')))
    feats=[]; buf=[]; total=0; t0=time.time()
    def flush():
        nonlocal buf
        if not buf: return
        x=torch.stack(buf).cuda()/255.
        x=interpolate(x,size=(224,224),mode='bilinear',align_corners=False)
        x=(x-mean)/std
        with torch.no_grad(): y=m(x)
        feats.append(y.float().cpu().half())
        buf=[]
    for f in files:
        c=av.open(f); n=0
        for fr in c.decode(video=0):
            arr=fr.to_ndarray(format='rgb24')  # H W 3 uint8
            buf.append(torch.from_numpy(arr).permute(2,0,1))
            n+=1
            if len(buf)==64: flush()
        flush(); total+=n; print(cam,Path(f).name,n,'total',total,'sec',round(time.time()-t0,1),flush=True)
    out=torch.cat(feats,0)
    print(cam,'features',out.shape,'total',total,flush=True)
    return out
fe=extract('image'); fw=extract('wrist_image')
print('frame counts',len(fe),len(fw),N)
# if mismatch, trim to min? report
assert len(fe)==N and len(fw)==N, (len(fe),len(fw),N)
np.savez('/mnt/data/wm_robust_vla_data/visual_feats_goal.npz', feat_ext=fe.numpy(), feat_wrist=fw.numpy(), proprio=np.stack(d['observation.state'].values).astype(np.float32), actions=np.stack(d['action'].values).astype(np.float32), episode=d['episode_index'].values.astype(np.int64), task=d['task_index'].values.astype(np.int64))
print('saved')
