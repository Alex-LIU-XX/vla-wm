#!/usr/bin/env python3
"""Annotate task0 G0.5 frames with Yuheng dense progress using LIBERO demo refs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/root/workspace/wm_robust_vla")
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot")
REF = ROOT / "results/g05_task0_fewshot/task0_libero_demo_frames_256.npy"
OUT = DATA / "yuheng_progress.npy"
sys.path.insert(0, "/mnt/data/yuheng_deps")
sys.path.insert(0, "/root/workspace/Yuheng")
from yuheng import Yuheng  # noqa: E402


def main():
    refs = np.load(REF)
    n = len(refs)
    key_idx = [0, 28, 55, 83, 110, n - 1]
    rprog = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ref_imgs = [Image.fromarray(refs[i]) for i in key_idx]
    frames = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    ids = np.arange(len(frames))
    model = Yuheng("4b", weights_dir="/mnt/data/wm_robust_vla_weights/yuheng/Yuheng-4B", device="cuda:0")
    scores = []
    t0 = time.time()
    for j in range(0, len(ids), 4):
        batch = [Image.fromarray(np.asarray(frames[i])) for i in ids[j:j + 4]]
        sc = model.predict_progress("open the middle drawer of the cabinet", ref_imgs, rprog,
                                    batch, batch_size=4)
        scores.extend(sc)
        if j % 80 == 0:
            print(j, len(ids), round(time.time() - t0, 1), flush=True)
    yp = np.asarray(scores, np.float32)
    np.save(OUT, yp)
    np.savez(DATA / "yuheng_progress_detail.npz", progress=yp, key_idx=np.asarray(key_idx),
             ref_progress=np.asarray(rprog), source="LIBERO task0 demo episode 0")
    print("saved", OUT, "shape", yp.shape, "min/max", float(yp.min()), float(yp.max()))


if __name__ == "__main__":
    main()
