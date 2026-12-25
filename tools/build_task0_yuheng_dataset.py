#!/usr/bin/env python3
"""Create the task0 few-shot dataset with Yuheng dense progress labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
SRC = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot")
DST = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot_yuheng")
FILES = ["frames_ext_256.npy", "features_ext_2ac.npy", "state7.npy",
         "demo_raw_action_sim.npy", "episode.npy", "step.npy"]


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = DST / name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(SRC / name)
    p = np.load(SRC / "yuheng_progress.npy").astype(np.float32)
    np.save(DST / "progress.npy", p)
    meta = json.loads((SRC / "meta.json").read_text())
    meta["progress"] = "Yuheng dense progress; LIBERO task0 demo ep0 refs 0,28,55,83,110,137"
    meta["progress_source"] = str(SRC / "yuheng_progress.npy")
    meta["progress_stats"] = {"min": float(p.min()), "max": float(p.max()), "mean": float(p.mean())}
    (DST / "meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", DST, p.shape)


if __name__ == "__main__":
    main()
