import json, shutil, glob
from pathlib import Path
import numpy as np
from PIL import Image
import g05.data.lerobot.datasets.util_v3 as u
u.is_valid_numpy_dtype_string = lambda s: s in {'float32','float64','int64','int32','uint8','bool','string'}
import g05.data.lerobot.lerobot_dataset_v3 as ld
import g05.data.lerobot.datasets.video_utils as vu
ld.validate_frame=lambda frame,features: None
ld.validate_episode_buffer=lambda buffer,episode_index,features: None
ld.write_tasks=u.write_tasks
ld.write_image=lambda image, fpath: Image.fromarray(image).save(fpath)
ld.get_file_size_in_mb=u.get_file_size_in_mb
ld.get_video_duration_in_s=vu.get_video_duration_in_s
ld.update_chunk_file_indices=u.update_chunk_file_indices
ld.concatenate_video_files=vu.concatenate_video_files
ld.DEFAULT_EPISODES_PATH=u.DEFAULT_EPISODES_PATH
def enc(imgs_dir, video_path, fps, **kwargs):
    d=Path(imgs_dir)
    for f in d.glob('frame-*.jpeg'): f.rename(d/(f.name.replace('frame-','frame_')))
    return vu.encode_video_frames(d,Path(video_path),fps,**kwargs)
ld.encode_video_frames=enc
from g05.data.lerobot.lerobot_dataset_v3 import LeRobotDataset
src=Path('/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot')
info=json.load(open(src/'meta/info.json'))
feats={k:v for k,v in info['features'].items() if k not in ('timestamp','frame_index','episode_index','index','task_index')}
base=Path('/root/workspace/wm_robust_vla/data/random_rots'); base.mkdir(exist_ok=True)
files=[f for f in sorted(glob.glob('/root/workspace/wm_robust_vla/data/random_recovery/ep_rand_*.npz')) if Path(f).stem in {'ep_rand_024','ep_rand_027','ep_rand_029'}]
for f in files:
    out=base/Path(f).stem
    if out.exists():
        print('exists',out,flush=True); continue
    z=np.load(f,allow_pickle=True)
    if 'images' not in z.files:
        print('skip corrupt',f,flush=True); continue
    imgs=z['images']; states=z['states']; acts=z['actions']; joints=z['joints']
    ds=LeRobotDataset.create(repo_id=f'local/{out.name}',fps=20,features=feats,root=out,robot_type='franka',use_videos=True)
    for i in range(len(acts)):
        ds.add_frame({'observation.images.image':imgs[i,0],'observation.images.wrist_image':imgs[i,1],'observation.state':states[i],'observation.states.ee_state':states[i,:6],'observation.states.joint_state':joints[i],'observation.states.gripper_state':states[i,6:8],'action':acts[i],'coarse_task_index':np.int64(0),'coarse_quality_index':np.int64(0),'quality_index':np.int64(0),'task':'turn on the stove'})
    ds.save_episode()
    ds.stop_image_writer()
    ds.finalize()
    print('saved',out,len(acts),flush=True)
