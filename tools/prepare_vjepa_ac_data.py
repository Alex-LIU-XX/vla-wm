"""Prepare 4 fps LIBERO-goal clips for V-JEPA 2-AC.

Outputs (under /mnt/data/wm_robust_vla_data/jepa_ac/):
  frames_ext_256.npy, frames_wrist_256.npy : uint8 [N,256,256,3]
  states7.npy       : float32 [N,7]  (x,y,z,roll,pitch,yaw,gripper-closedness)
  action_droid.npy  : float32 [N,7]  (state diff in DROID/2-AC convention)
  action_vla_sum.npy: float32 [N,7]  (sum of 5 native VLA commands over 4 fps step)
  episode.npy, task.npy, frame_index.npy, valid_next.npy
  clips8.npy        : int32 [M,8] indices of 4 fps frames (stride 2 in 4 fps units)
  meta.json
"""
import json
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path("/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot")
OUT = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT.mkdir(parents=True, exist_ok=True)
FPS = 20
STEP = 5  # 20 fps -> 4 fps
SIZE = 256
MAX_DEPTH = 0.08

t0 = time.time()
df = pd.read_parquet(
    ROOT / "data/chunk-000/file-000.parquet",
    columns=["observation.state", "action", "episode_index", "task_index", "frame_index"],
)
S8 = np.stack(df["observation.state"].values).astype(np.float32)
A_native = np.stack(df["action"].values).astype(np.float32)
ep_all = df["episode_index"].values.astype(np.int64)
task_all = df["task_index"].values.astype(np.int64)
frame_all = df["frame_index"].values.astype(np.int64)
Nall = len(df)

mask = (frame_all % STEP) == 0
idx_all = np.where(mask)[0]
N = len(idx_all)
out_for_global = np.full(Nall, -1, np.int32)
out_for_global[idx_all] = np.arange(N, dtype=np.int32)

# -- state 7D with normalized gripper closedness
S = np.empty((N, 7), np.float32)
S[:, :6] = S8[idx_all, :6]
S[:, 6] = np.clip(1.0 - (S8[idx_all, 6] - S8[idx_all, 7]) / MAX_DEPTH, 0.0, 1.0)
ep = ep_all[idx_all]
task = task_all[idx_all]
frame = frame_all[idx_all]
global_idx = idx_all.astype(np.int64)

# -- next sampled frame inside same episode
valid_next = np.zeros(N, bool)
next_idx = np.full(N, -1, np.int32)
for i in range(N - 1):
    if ep[i + 1] == ep[i]:
        valid_next[i] = True
        next_idx[i] = i + 1


def poses_to_diff(start, end):
    """start/end [7], DROID convention: xyz diff, rotation-matrix diff as xyz Euler, gripper diff."""
    xyz = end[:3] - start[:3]
    rs = Rotation.from_euler("xyz", start[3:6]).as_matrix()
    re = Rotation.from_euler("xyz", end[3:6]).as_matrix()
    theta = Rotation.from_matrix(re @ rs.T).as_euler("xyz")
    grip = end[6:7] - start[6:7]
    return np.concatenate([xyz, theta, grip]).astype(np.float32)


action_droid = np.zeros((N, 7), np.float32)
for i in np.where(valid_next)[0]:
    action_droid[i] = poses_to_diff(S[i], S[next_idx[i]])

# -- sum of native 5 commands over the same interval
action_vla_sum = np.zeros((N, 7), np.float32)
for i in np.where(valid_next)[0]:
    g = global_idx[i]
    action_vla_sum[i] = A_native[g:g + STEP].sum(0)

# -- decode 4 fps frames
print("decoding", Nall, "frames; sampled", N, flush=True)


def decode_to_memmap(cam, out_path):
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(N, SIZE, SIZE, 3))
    files = sorted((ROOT / f"videos/observation.images.{cam}/chunk-000").glob("*.mp4"))
    g = 0
    for f in files:
        cap = av.open(str(f))
        for fr in cap.decode(video=0):
            o = out_for_global[g] if g < Nall else -1
            if o >= 0:
                im = fr.to_ndarray(format="rgb24")
                im = np.asarray(Image.fromarray(im).resize((SIZE, SIZE), Image.BILINEAR))
                out[o] = im
            g += 1
        cap.close()
        print(cam, f.name, "global", g, "sec", round(time.time() - t0, 1), flush=True)
    if g != Nall:
        raise RuntimeError(f"{cam}: decoded {g} frames, expected {Nall}")
    out.flush()
    del out


decode_to_memmap("image", OUT / "frames_ext_256.npy")
decode_to_memmap("wrist_image", OUT / "frames_wrist_256.npy")

# -- clip starts: 8 consecutive 4 fps frames, stride 2, never crossing episodes
clips = []
cache = {}
for e in np.unique(ep):
    ids = np.where(ep == e)[0]
    cache[int(e)] = ids
    L = len(ids)
    for s in range(0, L - 8 + 1, 2):
        clips.append(ids[s:s + 8])
clips = np.stack(clips).astype(np.int32)
print("clips", clips.shape, "episodes", len(cache), flush=True)

np.savez(
    OUT / "meta_arrays.npz",
    state=S,
    action_droid=action_droid,
    action_vla_sum=action_vla_sum,
    episode=ep,
    task=task,
    frame_index=frame,
    global_index=global_idx,
    valid_next=valid_next,
    next_index=next_idx,
    clips8=clips,
)
meta = {
    "dataset": str(ROOT),
    "fps_source": FPS,
    "fps_4": 4,
    "frame_step": STEP,
    "image_size": SIZE,
    "num_frames_4fps": int(N),
    "num_episodes": int(len(np.unique(ep))),
    "num_clips8": int(len(clips)),
    "target_task": 9,
    "target_demo_episode": 383,
    "gripper_closedness": "1 - (joint6 - joint7) / 0.08, clipped to [0,1]",
    "action_droid": "state diff, xyz + rotation-matrix diff Euler + gripper delta",
    "note": "clip indices index rows of frames_ext_256.npy / states7 / actions",
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2), flush=True)
print("done", round(time.time() - t0, 1), "sec", flush=True)
