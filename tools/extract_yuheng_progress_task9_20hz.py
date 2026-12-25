#!/usr/bin/env python3
"""Dense 20 Hz Yuheng-4B progress labels for LIBERO-Goal task 9.

Unlike `yuheng_progress_target.npz` (911 labels at 4 fps), this script scores
every raw 20 Hz step: 50 episodes / 4,454 frames.  Frames are decoded from the
original external-camera videos and resized to 256x256 with the same PIL
pipeline used for the existing 4 fps cache.  The six ep-383 reference frames
(raw steps 0,15,30,45,60,75) and labels 0..1 are unchanged.

Output:
  /mnt/data/wm_robust_vla_data/jepa_ac/yuheng_progress_task9_20hz.npz
  /mnt/data/wm_robust_vla_data/jepa_ac/yuheng_progress_task9_20hz_summary.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/mnt/data/yuheng_deps")
sys.path.insert(0, "/root/workspace/Yuheng")

ROOT = Path("/root/workspace/wm_robust_vla")
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
DATASET = Path("/root/workspace/GalaxeaVLA/data/libero/libero_goal_no_noops_lerobot")
VIDEO_W = 512
VIDEO_H = 512
OUT = DATA / "yuheng_progress_task9_20hz.npz"
SUMMARY = DATA / "yuheng_progress_task9_20hz_summary.json"
FPS = 20


def glow_count(arr: np.ndarray) -> int:
    x = arr.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return int(((r > 0.45) & (g < 0.25) & (b < 0.25) & (r - g > 0.3)).sum())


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
    imgs = []
    arrs = []
    try:
        for _ in range(length):
            buf = proc.stdout.read(frame_bytes)
            if len(buf) != frame_bytes:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(VIDEO_H, VIDEO_W, 3)
            img = Image.fromarray(arr).resize((256, 256), Image.BILINEAR)
            imgs.append(img)
            arrs.append(np.asarray(img))
    finally:
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
    if rc != 0 or len(imgs) != length:
        raise RuntimeError(
            f"episode {int(row.name)}: got {len(imgs)} frames, expected {length}; "
            f"ffmpeg rc={rc}; {stderr.decode(errors='replace')[:500]}"
        )
    return imgs, arrs


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def auc_score(y, p):
    y = np.asarray(y).astype(bool)
    p = np.asarray(p)
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="", help="optional comma-separated subset, for smoke tests")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    # Compatibility with transformers 4.57: the released Yuheng tokenizer
    # config stores extra_special_tokens as a list, while this version of
    # PreTrainedTokenizerBase expects a name->token mapping.
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    _orig_special = PreTrainedTokenizerBase._set_model_specific_special_tokens

    def _patched_special(self, special_tokens):
        if isinstance(special_tokens, (list, tuple)):
            special_tokens = {str(t).strip("<|>"): t for t in special_tokens}
        return _orig_special(self, special_tokens)

    PreTrainedTokenizerBase._set_model_specific_special_tokens = _patched_special

    from yuheng import Yuheng  # noqa: E402

    meta = np.load(DATA / "meta_arrays.npz")
    ep4 = meta["episode"]
    Y4 = np.load(DATA / "yuheng_progress_target.npz")
    keyframes_4 = Y4["keyframes"].astype(int)
    frames4 = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    analysis = json.loads((DATA / "yuheng_analysis.json").read_text())
    stat = {int(r["episode"]): r for r in analysis["episodes"]}
    ep_meta = pd.read_parquet(
        DATASET / "meta/episodes/chunk-000/file-000.parquet"
    ).set_index("episode_index")

    ids_ref = np.where(ep4 == 383)[0]
    ref_imgs = [
        Image.fromarray(np.asarray(frames4[ids_ref[int(k)]]))
        for k in keyframes_4
    ]
    ref_prog = np.linspace(0, 1, len(keyframes_4))
    ref_raw = (keyframes_4 * 5).tolist()

    task_eps = sorted(np.unique(ep4[meta["task"] == 9]).tolist())
    if args.episodes:
        wanted = {int(x) for x in args.episodes.split(",")}
        task_eps = [e for e in task_eps if e in wanted]

    model = Yuheng(
        "4b",
        weights_dir="/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B",
        device="cuda:0",
    )

    all_ep, all_fi, all_p, all_glow = [], [], [], []
    t0 = time.time()
    for e in task_eps:
        e = int(e)
        length = int(ep_meta.loc[e, "length"])
        imgs, arrs = decode_episode(ep_meta.loc[e], length)
        scores = model.predict_progress(
            "turn on the stove", ref_imgs, ref_prog, imgs, batch_size=args.batch
        )
        scores = np.asarray(scores, np.float32)
        if len(scores) != length:
            raise RuntimeError(f"ep {e}: got {len(scores)} scores, expected {length}")
        glow = np.array([glow_count(a) for a in arrs], np.int32)
        all_ep.append(np.full(length, e, np.int32))
        all_fi.append(np.arange(length, dtype=np.int32))
        all_p.append(scores)
        all_glow.append(glow)
        print(
            f"ep {e}: {length} frames, score {scores[0]:.4f}->{scores[-1]:.4f}, "
            f"elapsed {time.time()-t0:.0f}s",
            flush=True,
        )

    ep_arr = np.concatenate(all_ep)
    fi_arr = np.concatenate(all_fi)
    prog = np.concatenate(all_p).astype(np.float32)
    glow_arr = np.concatenate(all_glow)

    # Dense red-glow success label: first frame with >10 red pixels, then 1.
    success = np.zeros(len(prog), np.float32)
    dense_glow = {}
    for e in task_eps:
        sel = ep_arr == e
        hit = np.where(glow_arr[sel] > 10)[0]
        tstar = int(hit[0]) if len(hit) else int(sel.sum()) - 1
        success[sel] = 0.0
        success[np.where(sel)[0][tstar:]] = 1.0
        dense_glow[e] = tstar

    # Compare with the old 4 fps labels at matching raw frame indices.
    old = {int(i): float(v) for i, v in zip(Y4["idx"], Y4["progress"])}
    dense_map = {(int(e), int(f)): float(v) for e, f, v in zip(ep_arr, fi_arr, prog)}
    old_vals, new_vals = [], []
    for e in task_eps:
        sel = ep4 == e
        for i in np.where(sel)[0]:
            f = int(meta["frame_index"][i])
            old_vals.append(float(Y4["all"][i]))
            new_vals.append(dense_map[(int(e), f)])
    old_vals = np.asarray(old_vals)
    new_vals = np.asarray(new_vals)

    per_ep = []
    for e in task_eps:
        sel = ep_arr == e
        p = prog[sel]
        per_ep.append({
            "episode": int(e),
            "n": int(sel.sum()),
            "start": float(p[0]),
            "end": float(p[-1]),
            "rho": rank_corr(np.arange(len(p)), p),
            "glow_start": int(dense_glow[int(e)]),
        })
    # Dense AUC vs dense glow-success.
    succ_auc = auc_score(success, prog)

    payload = {
        "n_episodes": int(len(task_eps)),
        "n_steps": int(len(prog)),
        "fps": FPS,
        "reference_episode": 383,
        "reference_raw_steps": ref_raw,
        "reference_labels": [float(x) for x in ref_prog],
        "reference_outputs": [
            float(dense_map[(383, int(s))]) for s in ref_raw
        ] if 383 in task_eps else None,
        "mean_rho": float(np.mean([r["rho"] for r in per_ep])),
        "mean_start": float(np.mean([r["start"] for r in per_ep])),
        "mean_end": float(np.mean([r["end"] for r in per_ep])),
        "succ_auc": succ_auc,
        "compare_4fps": {
            "n": int(len(old_vals)),
            "mae": float(np.abs(old_vals - new_vals).mean()),
            "max_abs": float(np.abs(old_vals - new_vals).max()),
            "corr": float(np.corrcoef(old_vals, new_vals)[0, 1]),
        },
        "episodes": per_ep,
    }

    np.savez_compressed(
        args.out,
        episode=ep_arr,
        frame_index=fi_arr,
        progress=prog,
        success=success,
        glow_count=glow_arr,
        ref_raw_steps=np.asarray(ref_raw, np.int32),
        ref_labels=ref_prog.astype(np.float32),
    )
    summary_path = SUMMARY if Path(args.out).resolve() == OUT.resolve() else Path(args.out).with_suffix(".summary.json")
    summary_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: v for k, v in payload.items() if k != "episodes"}, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
