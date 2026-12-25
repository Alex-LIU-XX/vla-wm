import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
D=Path('/mnt/data/wm_robust_vla_data/jepa_ac'); feats=np.load(D/'features_ext_2ac.npy',mmap_mode='r')
N=len(feats); out=np.empty((N,2816),np.float32)
for i in range(0,N,64):
    z=F.layer_norm(torch.from_numpy(np.asarray(feats[i:i+64])).float(),(1408,))
    z=z/(z.norm(dim=-1,keepdim=True)+1e-6)
    out[i:i+len(z)]=torch.cat([z.mean(1),z.max(1).values],1).numpy()
np.save(D/'pooled_ext_ln_meanmax.npy',out)
print('saved',out.shape)
