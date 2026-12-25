#!/usr/bin/env python3
"""Build the deployable raw-action tensor for task9 v3.1 data.

The v3.1 trainer consumed 7D state-delta actions derived from the true future
states.  For deployment we instead want the raw 7D OSC action that the policy
actually emits.  This script assembles the demo raw actions in the same
frame order as the 20Hz dataset; random and branch raw actions already exist
in ``task9_v31/raw``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
DATA31 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
DEMO = ROOT / "data/task9_demo_actions.npz"


def main():
    ep = np.load(DATA / "episode.npy").astype(np.int64)
    demo = np.load(DEMO)
    parts = []
    for e in range(383, 433):
        a = demo[f"ep{e}_a"].astype(np.float32).copy()
        # dataset stores gripper as 0=open/1=closed; simulator uses -1/1.
        a[:, 6] = 1.0 - 2.0 * a[:, 6]
        n = int(np.sum(ep == e))
        if len(a) != n:
            raise ValueError(f"episode {e}: action length {len(a)} vs frames {n}")
        parts.append(a)
    acts = np.concatenate(parts).astype(np.float32)
    assert len(acts) == len(ep), (len(acts), len(ep))
    np.save(DATA31 / "demo_raw_action_sim.npy", acts)

    tr = np.isin(ep, range(383, 428))
    mean = acts[tr].mean(0).astype(np.float32)
    std = np.maximum(acts[tr].std(0).astype(np.float32), 1e-6)
    meta = {
        "action_mean": mean.tolist(),
        "action_std": std.tolist(),
        "n_frames": int(len(acts)),
        "train_eps": list(range(383, 428)),
        "val_eps": list(range(428, 433)),
        "convention": "gripper converted 1-2*a; raw OSC action chunks from demo",
    }
    (DATA31 / "meta_raw_action.json").write_text(json.dumps(meta, indent=2))
    print("wrote", DATA31 / "demo_raw_action_sim.npy", acts.shape)
    print("train raw mean", mean)
    print("train raw std", std)
    print("random raw", np.load(DATA31 / "raw/random_actions_sim.npy").shape)
    print("branch raw", np.load(DATA31 / "raw/branch_actions_sim.npy").shape)
    print("wrote", DATA31 / "meta_raw_action.json")


if __name__ == "__main__":
    main()
