#!/usr/bin/env python3
"""Yuheng-4B dense progress for task9 v3.1/v3.3 branch and random frames.

This is the scale-up counterpart of extract_yuheng_progress_task9_20hz.py:
it does not read the deleted 4 fps cache.  Reference frames are taken from
the prepared task9_20hz success data (ep383 raw frames 0/15/30/45/60/75).
Input frames are the raw branch/random uint8 arrays created by
collect_task9_v31_data.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/root/workspace/vla-wm")
sys.path.insert(0, "/mnt/data/yuheng_deps")
sys.path.insert(0, "/root/workspace/Yuheng")
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
WEIGHTS = "/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B"
REF_STEPS = [0, 15, 30, 45, 60, 75]


def patch_tokenizer():
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    _orig = PreTrainedTokenizerBase._set_model_specific_special_tokens

    def _patched(self, special_tokens):
        if isinstance(special_tokens, (list, tuple)):
            special_tokens = {str(t).strip("<|>"): t for t in special_tokens}
        return _orig(self, special_tokens)

    PreTrainedTokenizerBase._set_model_specific_special_tokens = _patched


def load_refs(demo_dir: Path):
    ep = np.load(demo_dir / "episode.npy").astype(np.int64)
    fi = np.load(demo_dir / "frame_index.npy").astype(np.int64)
    frames = np.load(demo_dir / "frames_ext_256.npy", mmap_mode="r")
    ids = np.where(ep == 383)[0]
    m = {int(fi[i]): int(i) for i in ids}
    ref_imgs = [Image.fromarray(np.asarray(frames[m[k]])) for k in REF_STEPS]
    ref_prog = np.linspace(0.0, 1.0, len(REF_STEPS), dtype=np.float32)
    return ref_imgs, ref_prog


def score_frames(model, frames_path: Path, ref_imgs, ref_prog, batch: int):
    frames = np.load(frames_path, mmap_mode="r")
    n = len(frames)
    out = np.empty(n, np.float32)
    t0 = time.time()
    for i in range(0, n, batch):
        imgs = [Image.fromarray(np.asarray(frames[j])) for j in range(i, min(n, i + batch))]
        scores = np.asarray(model.predict_progress(
            "turn on the stove", ref_imgs, ref_prog, imgs, batch_size=batch
        ), np.float32)
        out[i:i + len(scores)] = scores[:len(imgs)]
        if i % (batch * 100) == 0:
            print(f"  scored {i}/{n} elapsed {time.time()-t0:.0f}s", flush=True)
    print(f"  scored {n} frames in {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale")
    ap.add_argument("--demo-dir", default=str(DATA))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-branch", action="store_true")
    ap.add_argument("--skip-random", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    raw_dir = data_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    patch_tokenizer()
    from yuheng import Yuheng

    ref_imgs, ref_prog = load_refs(Path(args.demo_dir))
    print(f"refs: ep383 raw frames {REF_STEPS} from {args.demo_dir}", flush=True)
    model = Yuheng("4b", weights_dir=WEIGHTS, device="cuda:0")

    sp = out_dir / "progress_yuheng_summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text())
        summary["ref_steps"] = REF_STEPS
        summary["data_dir"] = str(data_dir)
    else:
        summary = {"ref_steps": REF_STEPS, "data_dir": str(data_dir)}
    if not args.skip_branch:
        bf = raw_dir / "branch_frames_256.npy"
        n_frames = len(np.load(bf, mmap_mode="r"))
        F = 1 + 3 * 23
        if n_frames % F != 0:
            raise RuntimeError(f"branch frames {n_frames} not divisible by {F}")
        print(f"branch frames {n_frames}, points {n_frames // F}", flush=True)
        prog = np.clip(score_frames(model, bf, ref_imgs, ref_prog, args.batch), 0.0, 1.0)
        prog = prog.reshape(-1, F)
        start = prog[:, 0].astype(np.float32)
        target = prog[:, 1:].reshape(-1, 3, 23).astype(np.float32)
        np.save(out_dir / "branch_start_progress.npy", start)
        np.save(out_dir / "branch_progress.npy", target)
        summary["branch"] = {
            "n_points": int(len(start)),
            "start_min": float(start.min()), "start_max": float(start.max()),
            "target_min": float(target.min()), "target_max": float(target.max()),
            "per_branch_mean": target.mean((0, 2)).tolist(),
        }
        print("branch progress", json.dumps(summary["branch"]), flush=True)

    if not args.skip_random:
        rf = raw_dir / "random_frames_256.npy"
        n_frames = len(np.load(rf, mmap_mode="r"))
        print(f"random frames {n_frames}", flush=True)
        prog = np.clip(score_frames(model, rf, ref_imgs, ref_prog, args.batch), 0.0, 1.0)
        np.save(out_dir / "random_progress.npy", prog.astype(np.float32))
        summary["random"] = {
            "n_frames": int(n_frames),
            "min": float(prog.min()), "max": float(prog.max()), "mean": float(prog.mean()),
        }
        print("random progress", json.dumps(summary["random"]), flush=True)

    (out_dir / "progress_yuheng_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out_dir, flush=True)


if __name__ == "__main__":
    main()
