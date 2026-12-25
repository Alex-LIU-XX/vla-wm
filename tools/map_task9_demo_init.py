#!/usr/bin/env python3
"""Map each task-9 demo episode to an original LIBERO initial state.

The LIBERO demos start after 10 no-op open-gripper steps.  Because the 50
initial states are very close to each other, we first shortlist the 8 nearest
states after the no-ops, then replay the first 20 demo actions for each
candidate and keep the one with the smallest state error.

Run with the LIBERO venv:
  LIBERO_CONFIG_PATH=.../configs/libero_plus_config \
    /root/workspace/LIBERO-plus/.venv/bin/python tools/map_task9_demo_init.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, "/root/workspace/LIBERO-plus")
sys.path.insert(0, "/root/workspace/GalaxeaVLA/experiments/libero")
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from libero_eval_utils import quat2axisangle  # noqa: E402

INIT = "/root/workspace/LIBERO-plus/libero/libero/init_files/libero_goal/turn_on_the_stove.pruned_init"
BDDL = "/root/workspace/LIBERO-plus/libero/libero/bddl_files/libero_goal/turn_on_the_stove.bddl"
DEMO = ROOT / "data/task9_demo_actions.npz"
OUT = ROOT / "data/task9_demo_init_map.json"
N_TEST = 20


def state8(obs):
    return np.concatenate([
        obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"][:2],
    ]).astype(np.float32)


def main():
    init = np.array(torch.load(INIT, weights_only=False))
    z = np.load(DEMO)
    env = OffScreenRenderEnv(bddl_file_name=BDDL, camera_heights=64, camera_widths=64)
    env.seed(0)
    # states after the 10 open-gripper no-op steps
    post = []
    for j in range(len(init)):
        env.reset()
        env.set_init_state(init[j].copy())
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        post.append(state8(obs))
    post = np.stack(post)
    mapping = {}
    for e in range(383, 433):
        A = z[f"ep{e}_a"].copy()
        S = z[f"ep{e}_s"]
        A[:, 6] = 1.0 - 2.0 * A[:, 6]  # dataset 1=open -> sim -1=open
        d = np.linalg.norm(post - S[0][None], axis=1)
        cand = np.argsort(d)[:8]
        best = None
        for j in cand:
            env.reset()
            env.set_init_state(init[j].copy())
            for _ in range(10):
                env.step([0, 0, 0, 0, 0, 0, -1])
            errs = []
            for t in range(min(N_TEST, len(A) - 1)):
                obs, _, _, _ = env.step(A[t].tolist())
                errs.append(state8(obs) - S[t + 1])
            err = float(np.abs(np.stack(errs)).mean())
            if best is None or err < best[0]:
                best = (err, int(j))
        mapping[str(e)] = {"init_idx": best[1], "replay_mae20": best[0]}
        print(e, mapping[str(e)], flush=True)
    env.close()
    json.dump(mapping, open(OUT, "w"), indent=2)
    print("wrote", OUT, "mean replay mae", np.mean([v["replay_mae20"] for v in mapping.values()]))


if __name__ == "__main__":
    main()
