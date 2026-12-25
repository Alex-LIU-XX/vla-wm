#!/usr/bin/env python3
"""Create correct/opposite/random counterfactual branches from G0.5 rollout states."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
G05 = Path("/root/workspace/GalaxeaVLA_dlc")
sys.path.insert(0, str(G05))
sys.path.insert(0, str(G05 / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from experiments.libero.libero_eval_utils import (  # noqa: E402
    LIBERO_DUMMY_ACTION, ensure_libero_config,
)
from collect_g05_task9_trajectories import (  # noqa: E402
    make_env, qpos, state8,
)

MANIFEST = ROOT / "results/eval_plus_goal37/libero_plus_tasks.json"


def restore_env(env, d, t):
    env.reset()
    obs = env.regenerate_obs_from_state(d["sim_states"][t])
    ctrl = env.robots[0].controller
    ctrl.goal_pos = d["ctrl_goal_pos"][t].copy()
    ctrl.goal_ori = d["ctrl_goal_ori"][t].copy()
    ctrl.relative_ori = d["ctrl_rel_ori"][t].copy()
    ctrl.update()
    return obs


def parse_plan(s):
    out = []
    for part in s.split(";"):
        tid, ts = part.split(":")
        out.append((int(tid), [int(x) for x in ts.split(",")]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout_dir", default=str(ROOT / "results/g05_task9_action_scoring/rollouts"))
    ap.add_argument("--plan", default="577:60,80;578:70,80;580:80,90")
    ap.add_argument("--output", default=str(ROOT / "results/g05_task9_action_scoring/branches"))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    plan = parse_plan(args.plan)
    manifest = json.loads(Path(args.manifest).read_text())
    by_id = {int(r["task_id"]): r for r in manifest["tasks"] if r["suite"] == "libero_goal"}
    ensure_libero_config()
    from libero.libero import benchmark
    task_suite = benchmark.get_benchmark_dict()["libero_goal"]()

    roll = {tid: np.load(Path(args.rollout_dir) / str(tid) / "rollout.npz") for tid, _ in plan}
    # pool of 10-step chunks from other episodes; avoid the exact branch chunk
    pool = []
    for tid, d in roll.items():
        n = len(d["actions"])
        for t in range(0, n - 9, 10):
            pool.append((tp := int(tid), t, d["actions"][t:t + 10].copy()))
    rng = np.random.default_rng(args.seed)

    branch_meta = []
    frames, states, qs = [], [], []
    branch_actions = []
    for tid, ts in plan:
        row = by_id[tid]
        task = task_suite.get_task(tid)
        env = make_env(task, 7)
        d = roll[tid]
        n = len(d["actions"])
        for t in ts:
            if t + 10 >= n:
                print(f"[{tid}] skip t={t} (episode ends at {n})")
                continue
            sim_state = d["sim_states"][t].copy()
            q0 = float(d["qpos"][t])
            # random chunk from another episode (same 10-step length)
            while True:
                rt, rstep, rchunk = pool[rng.integers(len(pool))]
                if rt != tid:
                    break
            chunks = {
                "correct": d["actions"][t:t + 10].copy(),
                "opposite": -d["actions"][t:t + 10].copy(),
                "random": rchunk.copy(),
            }
            if t == ts[0]:
                # sanity check: does re-executing the correct chunk from the saved state match?
                obs = restore_env(env, d, t)
                qcheck = [float(qpos(env))]
                for k in range(10):
                    obs, _, _, _ = env.step(chunks["correct"][k].tolist())
                    qcheck.append(float(qpos(env)))
                print(f"[{tid}] t={t} correct replay qpos_end={qcheck[-1]:.4f} vs original={float(d['qpos'][t+10]):.4f}", flush=True)
            for name, chunk in chunks.items():
                if name == "correct":
                    lf = [np.asarray(x) for x in d["frames"][t:t + 11]]
                    ls = [np.asarray(x) for x in d["state8"][t:t + 11]]
                    lq = [float(x) for x in d["qpos"][t:t + 11]]
                    done = bool(d["success"][0] and t + 10 >= len(d["actions"]))
                else:
                    obs = restore_env(env, d, t)
                    lf = [np.asarray(obs["agentview_image"])[::-1, ::-1].copy()]
                    ls = [state8(obs)]
                    lq = [float(qpos(env))]
                    done = False
                    for k in range(10):
                        obs, _, done, _ = env.step(chunk[k].tolist())
                        lf.append(np.asarray(obs["agentview_image"])[::-1, ::-1].copy())
                        ls.append(state8(obs))
                        lq.append(float(qpos(env)))
                        if done:
                            break
                    while len(lf) < 11:
                        lf.append(lf[-1]); ls.append(ls[-1]); lq.append(lq[-1])
                frames.extend(lf); states.extend(ls); qs.extend(lq)
                branch_actions.append(chunk)
                branch_meta.append({
                    "task_id": tid, "branch_step": t, "variant": name,
                    "qpos_start": float(q0), "qpos_end": float(lq[-1]),
                    "random_source_task": int(rt), "random_source_step": int(rstep),
                    "success": bool(done),
                })
            print(f"[{tid}] t={t} q0={q0:.3f} " + " ".join(
                f"{b['variant']}:{b['qpos_end']:.3f}" for b in branch_meta[-3:]), flush=True)
        env.close()

    # arrays: branch, 11, ...
    fr = np.asarray(frames, np.uint8).reshape(-1, 3, 11, 256, 256, 3)
    st = np.asarray(states, np.float32).reshape(-1, 3, 11, 8)
    qa = np.asarray(qs, np.float32).reshape(-1, 3, 11)
    np.save(out / "branch_frames.npy", fr)
    np.save(out / "branch_states8.npy", st)
    np.save(out / "branch_qpos.npy", qa)
    np.save(out / "branch_actions.npy", np.asarray(branch_actions, np.float32).reshape(-1, 3, 10, 7))
    (out / "meta.json").write_text(json.dumps({
        "manifest": args.manifest, "plan": args.plan, "seed": args.seed,
        "n_points": len(fr), "branches": branch_meta,
    }, indent=2))
    print("wrote", out, "points", len(fr), "branches", len(branch_meta))


if __name__ == "__main__":
    main()
