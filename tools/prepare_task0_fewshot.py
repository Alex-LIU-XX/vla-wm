#!/usr/bin/env python3
"""Build a few-shot task-B dataset from G0.5 rollouts (base LIBERO task 0)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "tools"))
from prepare_task9_v31_data import encode_frames, state7_from_state8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout_dir", default=str(ROOT / "results/g05_task0_fewshot/rollouts"))
    ap.add_argument("--out", default="/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot")
    ap.add_argument("--train_ids", default="0,1,2")
    ap.add_argument("--val_ids", default="3,4")
    ap.add_argument("--qpos_open", type=float, default=0.145)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    roll = Path(args.rollout_dir)

    train_ids = [int(x) for x in args.train_ids.split(",")]
    val_ids = [int(x) for x in args.val_ids.split(",")]
    # Keep the trainer's episode-slot convention: 383.. are train, 428.. are val.
    mapping = {}
    for i, init_id in enumerate(train_ids):
        mapping[init_id] = 383 + i
    for i, init_id in enumerate(val_ids):
        mapping[init_id] = 428 + i

    frames, states, actions, prog, eps, steps = [], [], [], [], [], []
    for init_id in train_ids + val_ids:
        d = np.load(roll / f"0_{init_id}" / "rollout.npz")
        fr = d["frames"]; s8 = d["state8"]; q = d["qpos"].astype(np.float32)
        act = d["actions"].astype(np.float32)
        if len(act) == len(fr) - 1:
            act = np.concatenate([act, act[-1:]], axis=0)  # unused last transition
        assert len(act) == len(fr) == len(q), (len(act), len(fr), len(q))
        p = np.clip(-q / args.qpos_open, 0.0, 1.0).astype(np.float32)
        frames.append(fr); states.append(state7_from_state8(s8)); actions.append(act); prog.append(p)
        eps.append(np.full(len(fr), mapping[init_id], np.int64))
        steps.append(np.arange(len(fr), dtype=np.int64))
        print(init_id, "frames", len(fr), "qpos range", float(q.min()), float(q.max()),
              "progress end", float(p[-1]), flush=True)

    frames = np.concatenate(frames).astype(np.uint8)
    states = np.concatenate(states).astype(np.float32)
    actions = np.concatenate(actions).astype(np.float32)
    prog = np.concatenate(prog).astype(np.float32)
    ep = np.concatenate(eps).astype(np.int64)
    steps = np.concatenate(steps).astype(np.int64)

    np.save(out / "frames_ext_256.npy", frames)
    np.save(out / "state7.npy", states)
    np.save(out / "demo_raw_action_sim.npy", actions)
    np.save(out / "progress.npy", prog)
    np.save(out / "episode.npy", ep)
    np.save(out / "step.npy", steps)
    encode_frames(str(out / "frames_ext_256.npy"), str(out / "features_ext_2ac.npy"),
                  len(frames), batch=16)
    meta = {
        "task": "base LIBERO task0 open_the_middle_drawer_of_the_cabinet",
        "qpos_joint": "wooden_cabinet_1_middle_level",
        "progress": "clip(-qpos / qpos_open, 0, 1)",
        "qpos_open": args.qpos_open,
        "train_init_ids": train_ids, "val_init_ids": val_ids,
        "episode_mapping": {str(k): v for k, v in mapping.items()},
        "n_frames": int(len(frames)), "n_train_frames": int(np.isin(ep, [mapping[i] for i in train_ids]).sum()),
        "n_val_frames": int(np.isin(ep, [mapping[i] for i in val_ids]).sum()),
        "actions": "raw 7D OSC, gripper ±1 (sim convention)",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out, "meta", meta)


if __name__ == "__main__":
    main()
