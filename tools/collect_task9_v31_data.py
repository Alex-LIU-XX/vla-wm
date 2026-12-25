#!/usr/bin/env python3
"""Collect task-9 v3.1 data in LIBERO-Goal "turn on the stove".

Two datasets are collected from the original LIBERO task initial states:

1. Random-arm trajectories (50 starts x 80 steps).  A smooth random controller
   (OU actions, alternating open/close) explores states/actions far from the
   45 demonstrations.
2. Counterfactual branches.  For every demo episode we replay the demo in sim
   from its matched initial state, pick two branch points, and execute the
   correct action block, its elementwise negation, and a random block from
   another episode.  Future frames/states are recorded for L=10..32, so all
   three actions share the same start state (true counterfactual targets).

Run with the LIBERO venv (see README).  Outputs raw arrays under
/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/raw/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("/root/workspace/vla-wm")
sys.path.insert(0, "/root/workspace/LIBERO-plus")
sys.path.insert(0, "/root/workspace/GalaxeaVLA/experiments/libero")
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from libero_eval_utils import quat2axisangle  # noqa: E402

INIT = "/root/workspace/LIBERO-plus/libero/libero/init_files/libero_goal/turn_on_the_stove.pruned_init"
BDDL = "/root/workspace/LIBERO-plus/libero/libero/bddl_files/libero_goal/turn_on_the_stove.bddl"
DEMO = ROOT / "data/task9_demo_actions.npz"
MAP = ROOT / "data/task9_demo_init_map.json"
OUT = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/raw")
RES = 512
OUT_RES = 256
L_TARGETS = np.arange(10, 33, dtype=np.int64)
NOOP = [0, 0, 0, 0, 0, 0, -1]


def state8(obs):
    return np.concatenate([
        obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"][:2],
    ]).astype(np.float32)


def frame256(img):
    # robosuite's agentview_image is rotated 180 degrees relative to the
    # original LIBERO demo videos used to train v1/v2/v3.  Rotate it back so
    # collected random/branch frames share the demo orientation.
    img = img[::-1, ::-1]
    if img.shape[0] != OUT_RES:
        img = np.asarray(Image.fromarray(img).resize((OUT_RES, OUT_RES), Image.BILINEAR))
    return img.astype(np.uint8)


def reset_to_init(env, init, idx):
    env.reset()
    env.set_init_state(init[idx].copy())
    for _ in range(10):
        obs, _, _, _ = env.step(NOOP)
    return obs


def random_actions(rng, n, open_steps=25):
    a_xyz = np.zeros(3, np.float32)
    a_rot = np.zeros(3, np.float32)
    out = []
    for t in range(n):
        a_xyz = 0.8 * a_xyz + rng.normal(0, 0.12, 3)
        a_rot = 0.8 * a_rot + rng.normal(0, 0.03, 3)
        grip = -1.0 if (t // open_steps) % 2 == 0 else 1.0
        a = np.concatenate([np.clip(a_xyz, -0.8, 0.8), np.clip(a_rot, -0.25, 0.25), [grip]])
        out.append(a.astype(np.float32))
    return np.asarray(out, np.float32)


def collect_random(env, init, n_eps, n_steps, seed):
    rng = np.random.RandomState(seed)
    total = n_eps * n_steps
    frames = np.lib.format.open_memmap(OUT / "random_frames_256.npy", mode="w+", dtype=np.uint8, shape=(total, OUT_RES, OUT_RES, 3))
    states = np.empty((total, 8), np.float32)
    actions = np.empty((total, 7), np.float32)
    episodes = np.empty(total, np.int32)
    fidx = np.empty(total, np.int32)
    t0 = time.time()
    for i in range(n_eps):
        j = i % len(init)
        obs = reset_to_init(env, init, j)
        A = random_actions(rng, n_steps, open_steps=20 + 5 * (i % 3))
        for t in range(n_steps):
            obs, _, _, _ = env.step(A[t].tolist())
            k = i * n_steps + t
            frames[k] = frame256(obs["agentview_image"])
            states[k] = state8(obs)
            actions[k] = A[t]
            episodes[k] = 1000 + i
            fidx[k] = t
        if i % 5 == 0:
            print(f"random ep {i+1}/{n_eps} elapsed {time.time()-t0:.0f}s", flush=True)
    frames.flush()
    np.save(OUT / "random_states8.npy", states)
    np.save(OUT / "random_actions_sim.npy", actions)
    np.save(OUT / "random_episode.npy", episodes)
    np.save(OUT / "random_frame_index.npy", fidx)
    return n_eps, n_steps


def branch_points(n, n_points=2):
    bmax = max(0, n - 1 - int(L_TARGETS[-1]))
    if bmax <= 0:
        return []
    if n_points == 2:
        return sorted(set([min(int(round(0.25 * (n - 1))), bmax), min(int(round(0.50 * (n - 1))), bmax)]))
    # Scale-up mode: cover the full valid branch range [0, bmax].
    return sorted(set([min(int(round(f * bmax)), bmax) for f in np.linspace(0.0, 1.0, n_points)]))


def collect_branches(env, init, demo_map, n_eps, n_points, seed):
    rng = np.random.RandomState(seed)
    D = np.load(DEMO)
    eps = list(range(383, 433))[:n_eps]
    bps = []
    for e in eps:
        n = len(D[f"ep{e}_a"])
        for b in branch_points(n, n_points):
            bps.append((e, b))
    B = len(bps)
    F = 1 + 3 * len(L_TARGETS)
    frames = np.lib.format.open_memmap(
        OUT / "branch_frames_256.npy", mode="w+", dtype=np.uint8,
        shape=(B * F, OUT_RES, OUT_RES, 3),
    )
    br_episode = np.empty(B, np.int32)
    br_point = np.empty(B, np.int32)
    br_start_state = np.empty((B, 8), np.float32)
    br_states = np.zeros((B, 3, 33, 8), np.float32)       # 0=start, 1..32 after each step
    br_actions = np.empty((B, 3, 32, 7), np.float32)      # raw sim actions
    br_target_states = np.zeros((B, 3, len(L_TARGETS), 8), np.float32)
    br_valid = np.zeros((B, 3, len(L_TARGETS)), bool)
    br_random_src = np.empty((B, 2), np.int32)
    t0 = time.time()
    for bi, (e, b) in enumerate(bps):
        A = D[f"ep{e}_a"].copy()
        A[:, 6] = 1.0 - 2.0 * A[:, 6]
        S = D[f"ep{e}_s"]
        j = int(demo_map[str(e)]["init_idx"])
        obs = reset_to_init(env, init, j)
        n = len(A)
        replay_frames = np.empty((n, OUT_RES, OUT_RES, 3), np.uint8)
        replay_states = np.empty((n, 8), np.float32)
        replay_sim = [None] * n
        replay_frames[0] = frame256(obs["agentview_image"])
        replay_states[0] = state8(obs)
        replay_sim[0] = env.get_sim_state().copy()
        for t in range(n - 1):
            obs, _, _, _ = env.step(A[t].tolist())
            replay_frames[t + 1] = frame256(obs["agentview_image"])
            replay_states[t + 1] = state8(obs)
            replay_sim[t + 1] = env.get_sim_state().copy()
        # correct branch: use replay
        out = frames[bi * F:(bi + 1) * F]
        out[0] = replay_frames[b]
        br_episode[bi] = e
        br_point[bi] = b
        br_start_state[bi] = replay_states[b]
        br_states[bi, 0, 0] = replay_states[b]
        br_states[bi, 0, 1:] = replay_states[b + 1:b + 33]
        br_actions[bi, 0] = A[b:b + 32]
        ok_c = (b + L_TARGETS) < n
        br_valid[bi, 0] = ok_c
        for li, L in enumerate(L_TARGETS):
            out[1 + li] = replay_frames[min(n - 1, b + L)]
            br_target_states[bi, 0, li] = replay_states[min(n - 1, b + L)]
        # random block source (same length block from another episode)
        while True:
            e2 = int(eps[rng.randint(len(eps))])
            A2 = D[f"ep{e2}_a"].copy()
            A2[:, 6] = 1.0 - 2.0 * A2[:, 6]
            max_start = len(A2) - 32
            if max_start > 0:
                j2 = int(rng.randint(0, max_start + 1))
                break
        block_rand = A2[j2:j2 + 32]
        blocks = {"opposite": -A[b:b + 32], "random": block_rand}
        br_random_src[bi] = [e2, j2]
        sim_state = replay_sim[b]
        for bi_type, name in enumerate(("opposite", "random"), start=1):
            env.reset()
            obs = env.regenerate_obs_from_state(sim_state)
            br_states[bi, bi_type, 0] = state8(obs)
            br_actions[bi, bi_type] = blocks[name]
            done = False
            completed = 0
            last_frame = out[0]
            neg_frames = {}
            for t in range(32):
                if done:
                    break
                try:
                    obs, _, done, _ = env.step(blocks[name][t].tolist())
                except ValueError:
                    done = True
                    break
                completed = t + 1
                br_states[bi, bi_type, completed] = state8(obs)
                if int(L_TARGETS[0]) <= completed <= int(L_TARGETS[-1]):
                    img = frame256(obs["agentview_image"])
                    neg_frames[completed] = img
                    last_frame = img
            for li, L in enumerate(L_TARGETS):
                L = int(L)
                if L <= completed:
                    br_valid[bi, bi_type, li] = True
                    br_target_states[bi, bi_type, li] = br_states[bi, bi_type, L]
                    out[1 + len(L_TARGETS) * bi_type + li] = neg_frames[L]
                else:
                    br_valid[bi, bi_type, li] = False
                    fill = max(0, completed)
                    br_target_states[bi, bi_type, li] = br_states[bi, bi_type, fill]
                    out[1 + len(L_TARGETS) * bi_type + li] = last_frame
        if bi % 2 == 0:
            print(f"branch {bi+1}/{B} ep {e} b {b} elapsed {time.time()-t0:.0f}s", flush=True)
    frames.flush()
    np.save(OUT / "branch_episode.npy", br_episode)
    np.save(OUT / "branch_point.npy", br_point)
    np.save(OUT / "branch_start_state8.npy", br_start_state)
    np.save(OUT / "branch_states8.npy", br_states)
    np.save(OUT / "branch_actions_sim.npy", br_actions)
    np.save(OUT / "branch_target_states8.npy", br_target_states)
    np.save(OUT / "branch_valid.npy", br_valid)
    np.save(OUT / "branch_random_source.npy", br_random_src)
    np.save(OUT / "branch_L.npy", L_TARGETS)
    return B


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-eps", type=int, default=50)
    ap.add_argument("--random-steps", type=int, default=80)
    ap.add_argument("--branch-eps", type=int, default=50)
    ap.add_argument("--branch-points", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--skip-branch", action="store_true")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    init = np.array(torch.load(INIT, weights_only=False))
    demo_map = json.load(open(MAP))
    env = OffScreenRenderEnv(bddl_file_name=BDDL, camera_heights=RES, camera_widths=RES)
    env.seed(0)
    t0 = time.time()
    meta = {"fps": 20, "init": INIT, "bddl": BDDL, "L_targets": L_TARGETS.tolist()}
    if not args.skip_random:
        n, s = collect_random(env, init, args.random_eps, args.random_steps, args.seed)
        meta["random"] = {"n_episodes": n, "n_steps": s, "n_frames": n * s}
    if not args.skip_branch:
        B = collect_branches(env, init, demo_map, args.branch_eps, args.branch_points, args.seed)
        meta["branch"] = {
            "n_branch_points": B, "n_episodes": args.branch_eps,
            "n_points": args.branch_points, "frames_per_point": 1 + 3 * len(L_TARGETS),
            "n_frames": B * (1 + 3 * len(L_TARGETS)),
        }
    env.close()
    meta["elapsed_sec"] = time.time() - t0
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("done", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
