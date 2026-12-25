#!/usr/bin/env python3
"""Convert raw v3.1 data to VJEPA features + 20 Hz state/action arrays.

Inputs: /mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/raw/
Outputs: /mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/{random,branch}/

Run with the Galaxea venv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path("/root/workspace/vla-wm")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import vjepa2_ac_vit_giant, _clean_backbone_key  # noqa: E402
from src.models.ac_value_predictor import state_delta  # noqa: E402

RAW = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/raw")
OUT = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
DEMO = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))


def state7_from_state8(s8: np.ndarray) -> np.ndarray:
    s8 = s8.astype(np.float32)
    flat = s8.reshape(-1, 8)
    s7 = np.empty(flat.shape[:-1] + (7,), np.float32)
    s7[:, :3] = flat[:, :3]
    s7[:, 3:6] = Rotation.from_rotvec(flat[:, 3:6]).as_euler("xyz")
    s7[:, 6] = np.clip(1.0 - (flat[:, 6] - flat[:, 7]) / 0.08, 0.0, 1.0)
    return s7.reshape(s8.shape[:-1] + (7,))


def action_delta_arrays(s7: np.ndarray) -> np.ndarray:
    """s7: [..., T, 7] -> delta [..., T-1, 7]."""
    flat = s7.reshape(-1, s7.shape[-2], 7)
    out = np.zeros_like(flat[:, :-1], dtype=np.float32)
    for i in range(flat.shape[0]):
        s0 = torch.from_numpy(flat[i, :-1]).float()
        s1 = torch.from_numpy(flat[i, 1:]).float()
        out[i] = state_delta(s0, s1).numpy()
    return out.reshape(s7.shape[:-2] + (s7.shape[-2] - 1, 7))


def encode_frames(frames_path: str, features_path: str, n: int, batch: int = 16):
    encoder, _ = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    encoder.load_state_dict(_clean_backbone_key(state["encoder"]), strict=False)
    del state
    encoder = encoder.cuda().eval().to(torch.bfloat16)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None].to(torch.bfloat16)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None].to(torch.bfloat16)
    frames = np.load(frames_path, mmap_mode="r")
    feats = np.lib.format.open_memmap(features_path, mode="w+", dtype=np.float16, shape=(n, 256, 1408))
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, batch):
            b = min(batch, n - i)
            x = torch.from_numpy(np.array(frames[i:i + b])).cuda().float()
            x = x.permute(0, 3, 1, 2) / 255.0
            x = (x - mean) / std
            x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = encoder(x).float()
            feats[i:i + b] = y.to(torch.float16).cpu().numpy()
            if i % (batch * 50) == 0:
                print(f"feats {i}/{n} {time.time()-t0:.0f}s", flush=True)
    feats.flush(); del feats
    print("encoded", n, "frames in", round(time.time() - t0, 1), "s", flush=True)


def main():
    global RAW, OUT, DEMO
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--demo", default=str(DEMO))
    args = ap.parse_args()
    RAW = Path(args.raw)
    OUT = Path(args.out)
    DEMO = Path(args.demo)
    OUT.mkdir(parents=True, exist_ok=True)
    # demo train action stats (same convention as v3)
    demo_state = np.load(DEMO / "state7.npy").astype(np.float32)
    demo_ep = np.load(DEMO / "episode.npy").astype(np.int64)
    demo_action = np.load(DEMO / "action_delta.npy").astype(np.float32)
    valid = np.zeros(len(demo_ep), bool); valid[:-1] = demo_ep[1:] == demo_ep[:-1]
    tr = np.isin(demo_ep, TRAIN_EPS) & valid
    action_mean = demo_action[tr].mean(0).astype(np.float32)
    action_std = np.maximum(demo_action[tr].std(0).astype(np.float32), 1e-6)

    meta = {
        "action_mean": action_mean.tolist(), "action_std": action_std.tolist(),
        "val_random_eps": list(range(1040, 1050)),
        "train_demo_eps": TRAIN_EPS, "val_demo_eps": VAL_EPS,
    }

    # ---------------- random-arm data ----------------
    rng = np.load(RAW / "random_states8.npy")
    rep = np.load(RAW / "random_episode.npy")
    rfi = np.load(RAW / "random_frame_index.npy")
    r_eps = np.unique(rep)
    if 1080 in set(int(e) for e in r_eps):
        meta["val_random_eps"] = [int(e) for e in r_eps if int(e) >= 1080]
    else:
        meta["val_random_eps"] = [int(e) for e in r_eps if int(e) >= 1040]
    n_r = len(rng)
    rs7 = state7_from_state8(rng)
    rad = np.zeros_like(rs7)
    for e in np.unique(rep):
        ids = np.where(rep == e)[0]
        rad[ids] = np.concatenate([action_delta_arrays(rs7[ids]), np.zeros((1, 7), np.float32)], 0)
    np.save(OUT / "random_state7.npy", rs7)
    np.save(OUT / "random_action_delta.npy", rad)
    np.save(OUT / "random_episode.npy", rep)
    np.save(OUT / "random_frame_index.npy", rfi)
    meta["random"] = {
        "n_frames": int(n_r), "n_episodes": int(len(np.unique(rep))),
        "episode_ids": [int(x) for x in np.unique(rep)],
        "n_valid_transitions": int(sum(len(np.where(rep == e)[0]) - 1 for e in np.unique(rep))),
    }
    encode_frames(str(RAW / "random_frames_256.npy"), str(OUT / "random_features_ext_2ac.npy"), n_r)

    # ---------------- counterfactual branches ----------------
    bstates8 = np.load(RAW / "branch_states8.npy")          # [B,3,33,8]
    btarget8 = np.load(RAW / "branch_target_states8.npy")   # [B,3,23,8]
    bstart8 = np.load(RAW / "branch_start_state8.npy")      # [B,8]
    bep = np.load(RAW / "branch_episode.npy")
    bpt = np.load(RAW / "branch_point.npy")
    bvalid = np.load(RAW / "branch_valid.npy")
    bL = np.load(RAW / "branch_L.npy")
    B = len(bep)
    bstates7 = state7_from_state8(bstates8)
    btarget7 = state7_from_state8(btarget8)
    bstart7 = state7_from_state8(bstart8)
    bact = action_delta_arrays(bstates7)                    # [B,3,32,7]
    # layout: start, correct targets, opposite targets, random targets
    F = 1 + 3 * len(bL)
    start_idx = (np.arange(B, dtype=np.int64) * F)[:, None, None]
    target_idx = np.empty((B, 3, len(bL)), np.int64)
    for bi in range(3):
        target_idx[:, bi, :] = (np.arange(B, dtype=np.int64) * F)[:, None] + 1 + bi * len(bL) + np.arange(len(bL))[None, :]
    np.save(OUT / "branch_state7.npy", bstates7.reshape(B, 3, 33, 7).astype(np.float32))
    np.save(OUT / "branch_start_state7.npy", bstart7)
    np.save(OUT / "branch_target_state7.npy", btarget7)
    np.save(OUT / "branch_action_delta.npy", bact.astype(np.float32))
    np.save(OUT / "branch_episode.npy", bep)
    np.save(OUT / "branch_point.npy", bpt)
    np.save(OUT / "branch_valid.npy", bvalid)
    np.save(OUT / "branch_start_feat_idx.npy", start_idx[:, 0, 0])
    np.save(OUT / "branch_target_feat_idx.npy", target_idx)
    np.save(OUT / "branch_L.npy", bL)
    # fidelity of the correct branch to the original dataset action delta
    demo_offsets = {}
    for e in range(383, 433):
        demo_offsets[e] = int(np.where(demo_ep == e)[0][0])
    diffs = []
    for i, e in enumerate(bep):
        e = int(e); b = int(bpt[i]); o = demo_offsets[e]
        # action delta in demo at b..b+31 (dataset action_delta), for L=10..32
        for li, L in enumerate(bL):
            if bvalid[i, 0, li]:
                diffs.append(float(np.abs(bact[i, 0, :L] - demo_action[o + b:o + b + L]).mean()))
    meta["branch"] = {
        "n_branch_points": int(B), "n_target_L": int(len(bL)),
        "n_frames": int(B * F),
        "action_delta_correct_vs_demo_mae": float(np.mean(diffs)),
        "train_points": int(np.isin(bep, TRAIN_EPS).sum()),
        "val_points": int(np.isin(bep, VAL_EPS).sum()),
        "valid_fraction": bvalid.mean((0, 2)).tolist(),
    }
    encode_frames(str(RAW / "branch_frames_256.npy"), str(OUT / "branch_features_ext_2ac.npy"), int(B * F))

    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
