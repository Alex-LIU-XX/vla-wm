"""Fix 2-AC state/action orientation convention: rotvec -> Euler xyz.

The LIBERO dataset stores orientation as a rotation vector (axis-angle), while
V-JEPA 2-AC was trained on absolute Euler xyz states and Euler delta actions.
We reconstruct states/actions in the 2-AC convention. Frames/features unchanged.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

D = Path('/mnt/data/wm_robust_vla_data/jepa_ac')
ROOT = Path('/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot')
A = dict(np.load(D/'meta_arrays.npz'))
print('backing up old arrays')
if not (D/'meta_arrays_rotvec.npz').exists():
    np.savez(D/'meta_arrays_rotvec.npz', **A)
df = pd.read_parquet(ROOT/'data/chunk-000/file-000.parquet', columns=['observation.state','action','episode_index','task_index','frame_index'])
S8 = np.stack(df['observation.state'].values).astype(np.float32)
g = A['global_index']
N = len(g)
S = np.empty((N,7),np.float32)
S[:,:3] = S8[g,:3]
S[:,3:6] = Rotation.from_rotvec(S8[g,3:6]).as_euler('xyz')
S[:,6] = np.clip(1.0 - (S8[g,6]-S8[g,7])/0.08, 0, 1)
# action: rotation-matrix diff from Euler states, exactly the DROID convention
A_droid = np.zeros((N,7),np.float32)
for i in np.where(A['valid_next'])[0]:
    j = A['next_index'][i]
    s0, s1 = S[i], S[j]
    xyz = s1[:3]-s0[:3]
    R0 = Rotation.from_euler('xyz', s0[3:6]).as_matrix()
    R1 = Rotation.from_euler('xyz', s1[3:6]).as_matrix()
    ang = Rotation.from_matrix(R1 @ R0.T).as_euler('xyz')
    grip = s1[6:7]-s0[6:7]
    A_droid[i] = np.r_[xyz, ang, grip]
A['state'] = S
A['action_droid'] = A_droid
np.savez(D/'meta_arrays.npz', **{k:v for k,v in A.items()})
print('saved; state std', S.std(0), 'action std', A_droid[A['valid_next']].std(0))
