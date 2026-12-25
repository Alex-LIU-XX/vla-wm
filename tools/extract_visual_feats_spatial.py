import glob,time
from pathlib import Path
import numpy as np, torch, av, timm
import pyarrow.parquet as pq
from torch.nn.functional import interpolate, adaptive_avg_pool2d
torch.set_num_threads(4)
root=Path('/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot')
d=pq.read_table(root/'data/chunk-000/file-000.parquet').to_pandas(); N=len(d)
m=timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m',pretrained=True,num_classes=0,img_size=224).eval().cuda()
mean=torch.tensor([0.485,0.456,0.406])[None,:,None,None].cuda(); std=torch.tensor([0.229,0.224,0.225])[None,:,None,None].cuda()
def extract(cam):
    files=sorted(glob.glob(str(root/f'videos/observation.images.{cam}/chunk-000/*.mp4')))
    feats=[]; buf=[]; total=0; t0=time.time()
    def flush():
        nonlocal buf
        if not buf: return
        x=torch.stack(buf).cuda()/255.
        x=interpolate(x,size=(224,224),mode='bilinear',align_corners=False); x=(x-mean)/std
        with torch.no_grad(): f=m.forward_features(x)
        p=f[:,-256:].reshape(-1,16,16,1024).permute(0,3,1,2)  # B,1024,16,16
        p=adaptive_avg_pool2d(p,4).flatten(2).permute(0,2,1)  # B,16,1024
        feats.append(p.float().cpu().half()); buf=[]
    for f in files:
        c=av.open(f); n=0
        for fr in c.decode(video=0):
            buf.append(torch.from_numpy(fr.to_ndarray(format='rgb24')).permute(2,0,1)); n+=1
            if len(buf)==64: flush()
        flush(); total+=n; print(cam,Path(f).name,n,'total',total,'sec',round(time.time()-t0,1),flush=True)
    out=torch.cat(feats,0); print(cam,out.shape,total,flush=True); return out
fe=extract('image'); fw=extract('wrist_image')
assert len(fe)==N and len(fw)==N
np.savez('/mnt/data/wm_robust_vla_data/visual_feats_spatial_goal.npz',feat_ext=fe.numpy(),feat_wrist=fw.numpy(),proprio=np.stack(d['observation.state'].values).astype(np.float32),actions=np.stack(d['action'].values).astype(np.float32),episode=d['episode_index'].values.astype(np.int64),task=d['task_index'].values.astype(np.int64))
print('saved')
