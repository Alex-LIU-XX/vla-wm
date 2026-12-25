#!/usr/bin/env python3
"""Prepare 20 Hz task-9 data for the VJEPA-AR value model.

Outputs under /mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/:
  frames_ext_256.npy        (4454, 256, 256, 3) uint8
  features_ext_2ac.npy      (4454, 256, 1408) fp16, frozen official encoder
  state7.npy                (4454, 7) float32
  action7.npy               (4454, 7) float32
  episode.npy               (4454,) int32
  frame_index.npy           (4454,) int32
  progress.npy              (4454,) float32  (dense Yuheng)
  success.npy               (4454,) float32  (dense glow, not used in this run)
  meta.json

Frames are decoded from the original 20 Hz external-camera videos and resized
to 256x256 with PIL BILINEAR (same pipeline as the cached 4 fps frames).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path("/root/workspace/wm_robust_vla")
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT = DATA / "task9_20hz"
DATASET = Path("/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot")
CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
FPS = 20
VIDEO_W = VIDEO_H = 512
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))


def decode_episode(row, length: int):
    fidx = int(row["videos/observation.images.image/file_index"])
    start = float(row["videos/observation.images.image/from_timestamp"])
    src = DATASET / f"videos/observation.images.image/chunk-000/file-{fidx:03d}.mp4"
    cmd = [
        "ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(src),
        "-t", f"{length / FPS:.3f}", "-frames:v", str(length),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = VIDEO_W * VIDEO_H * 3
    frames = []
    try:
        for _ in range(length):
            buf = proc.stdout.read(frame_bytes)
            if len(buf) != frame_bytes:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(VIDEO_H, VIDEO_W, 3)
            frames.append(np.asarray(Image.fromarray(arr).resize((256, 256), Image.BILINEAR)))
    finally:
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
    if rc != 0 or len(frames) != length:
        raise RuntimeError(
            f"episode {int(row.name)}: got {len(frames)} frames, expected {length}; "
            f"ffmpeg rc={rc}; {stderr.decode(errors='replace')[:500]}"
        )
    return np.stack(frames)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    meta4 = np.load(DATA / "meta_arrays.npz")
    ep4, fi4, task4 = meta4["episode"], meta4["frame_index"], meta4["task"]
    frames4 = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    feats4 = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    dense = np.load(DATA / "yuheng_progress_task9_20hz.npz")
    d_ep, d_fi, d_prog, d_succ = dense["episode"], dense["frame_index"], dense["progress"], dense["success"]

    ep_meta = pd.read_parquet(DATASET / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    df = pd.read_parquet(
        DATASET / "data/chunk-000/file-000.parquet",
        columns=["episode_index", "frame_index", "observation.state", "action"],
    )
    df = df[(df.episode_index >= 383) & (df.episode_index <= 432)].sort_values(
        ["episode_index", "frame_index"]
    ).reset_index(drop=True)

    lengths = {e: int(ep_meta.loc[e, "length"]) for e in range(383, 433)}
    total = sum(lengths.values())
    assert total == len(d_ep) == len(df), (total, len(d_ep), len(df))

    episodes, frame_idxs = [], []
    for e in range(383, 433):
        L = lengths[e]
        episodes.append(np.full(L, e, np.int32))
        frame_idxs.append(np.arange(L, dtype=np.int32))
    episodes = np.concatenate(episodes)
    frame_idxs = np.concatenate(frame_idxs)
    assert np.array_equal(episodes, d_ep.astype(np.int32))
    assert np.array_equal(frame_idxs, d_fi.astype(np.int32))

    frames = np.lib.format.open_memmap(OUT / "frames_ext_256.npy", mode="w+", dtype=np.uint8, shape=(total, 256, 256, 3))
    for e in range(383, 433):
        L = lengths[e]
        arr = decode_episode(ep_meta.loc[e], L)
        off = int(np.where(episodes == e)[0][0])
        frames[off:off + L] = arr
        # verify the 4 fps samples against the existing cache
        old_ids = np.where((ep4 == e))[0]
        for k, oid in enumerate(old_ids):
            assert fi4[oid] == 5 * k
            if k % 10 == 0 or k == len(old_ids) - 1:
                diff = np.abs(arr[5 * k].astype(np.int16) - np.asarray(frames4[oid]).astype(np.int16)).mean()
                if diff > 0:
                    print(f"warning ep{e} sample{k} frame diff {diff:.4f}", flush=True)
        print(f"frames ep{e} {L} elapsed {time.time()-t0:.0f}s", flush=True)
    frames.flush(); del frames

    S8 = np.stack(df["observation.state"].values).astype(np.float32)
    A7 = np.stack(df["action"].values).astype(np.float32)
    S7 = np.empty((len(S8), 7), np.float32)
    S7[:, :3] = S8[:, :3]
    # The source dataset stores orientation as a rotation vector; convert to
    # the Euler-xyz convention used by the 2-AC predictor and macro actions.
    S7[:, 3:6] = Rotation.from_rotvec(S8[:, 3:6]).as_euler("xyz")
    S7[:, 6] = np.clip(1.0 - (S8[:, 6] - S8[:, 7]) / 0.08, 0.0, 1.0)
    np.save(OUT / "state7.npy", S7)
    np.save(OUT / "action7.npy", A7)
    np.save(OUT / "episode.npy", episodes)
    np.save(OUT / "frame_index.npy", frame_idxs)
    np.save(OUT / "progress.npy", d_prog.astype(np.float32))
    np.save(OUT / "success.npy", d_succ.astype(np.float32))

    # verify 4 fps state/action alignment
    state_diff = 0.0
    for i in range(len(ep4)):
        if task4[i] != 9:
            continue
        e, f = int(ep4[i]), int(fi4[i])
        j = int(np.where((episodes == e) & (frame_idxs == f))[0][0])
        state_diff = max(state_diff, float(np.abs(S7[j] - meta4["state"][i]).max()))
    print("max state diff vs 4fps", state_diff, flush=True)

    # frozen official VJEPA encoder features
    sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
    from src.hub.backbones import vjepa2_ac_vit_giant, _clean_backbone_key  # noqa: E402

    encoder, _ = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    encoder.load_state_dict(_clean_backbone_key(state["encoder"]), strict=False)
    del state
    encoder = encoder.cuda().eval().to(torch.bfloat16)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None].to(torch.bfloat16)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None].to(torch.bfloat16)
    frames = np.load(OUT / "frames_ext_256.npy", mmap_mode="r")
    feats = np.lib.format.open_memmap(OUT / "features_ext_2ac.npy", mode="w+", dtype=np.float16, shape=(total, 256, 1408))
    batch = 16
    with torch.no_grad():
        for i in range(0, total, batch):
            b = min(batch, total - i)
            x = torch.from_numpy(np.array(frames[i:i + b])).cuda().float()
            x = x.permute(0, 3, 1, 2) / 255.0
            x = (x - mean) / std
            x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = encoder(x).float()
            if y.shape[1] != 256:
                raise RuntimeError(y.shape)
            feats[i:i + b] = y.to(torch.float16).cpu().numpy()
            if i % (batch * 40) == 0:
                print(f"features {i}/{total} {time.time()-t0:.0f}s", flush=True)
    feats.flush(); del feats

    # compare features at the 911 4 fps points with the existing 4 fps cache
    new_feats = np.load(OUT / "features_ext_2ac.npy", mmap_mode="r")
    diffs = []
    for i in range(len(ep4)):
        if task4[i] != 9:
            continue
        e, f = int(ep4[i]), int(fi4[i])
        j = int(np.where((episodes == e) & (frame_idxs == f))[0][0])
        diffs.append(float(np.abs(new_feats[j].astype(np.float32) - np.asarray(feats4[i]).astype(np.float32)).mean()))
    meta = {
        "task": 9,
        "fps": FPS,
        "n_frames": int(total),
        "train_episodes": TRAIN_EPS,
        "val_episodes": VAL_EPS,
        "n_train_frames": int(sum(lengths[e] for e in TRAIN_EPS)),
        "n_val_frames": int(sum(lengths[e] for e in VAL_EPS)),
        "encoder": "official VJEPA-2AC ViT-g frozen",
        "action": "raw 7D dataset action (to be z-scored by train split)",
        "state": "7D x,y,z,roll,pitch,yaw,gripper-closedness",
        "progress": "yuheng_progress_task9_20hz.npz",
        "feature_mae_vs_4fps": float(np.mean(diffs)),
        "feature_max_mae_vs_4fps": float(np.max(diffs)),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    print("done", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
