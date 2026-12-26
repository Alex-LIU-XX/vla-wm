#!/usr/bin/env python3
"""Encode start-frame features for the large G0.5 branch dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/vla-wm")
sys.path.insert(0, str(ROOT / "tools"))
from prepare_task9_v31_data import encode_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "results/g05_task9_action_scoring/branches_500"))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    d = Path(args.data_dir)
    frames = np.load(d / "branch_frames_start.npy", mmap_mode="r")
    n = int(frames.shape[0] * frames.shape[1])
    flat = d / "branch_frames_start_flat.npy"
    np.save(flat, np.asarray(frames).reshape(n, 256, 256, 3))
    out = d / "branch_features_start.npy"
    encode_frames(str(flat), str(out), n, batch=args.batch)
    flat.unlink()
    print("wrote", out, "shape", (n, 256, 1408))


if __name__ == "__main__":
    main()
