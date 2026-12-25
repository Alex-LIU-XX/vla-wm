#!/usr/bin/env python3
"""Run G0.5 AR on selected LIBERO-plus task9 variants and save 20 Hz trajectories.

Records images, EEF state, actions, and the true stove-knob angle at every step.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/root/workspace/wm_robust_vla")
G05 = Path("/root/workspace/GalaxeaVLA_dlc")
sys.path.insert(0, str(G05))
sys.path.insert(0, str(G05 / "src"))
sys.path.insert(0, str(ROOT))

from experiments.libero.libero_eval_utils import (  # noqa: E402
    LIBERO_DUMMY_ACTION,
    LiberoGripperCommandState,
    build_libero_raw_obs,
    ensure_libero_config,
    single_action_to_libero_action,
)
from scripts.utils.policy_ws_client import MultiPolicyWSClient  # noqa: E402


def state8(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate([
        obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"][:2],
    ]).astype(np.float32)


def make_env(task, seed=7):
    import pathlib
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(seed)
    return env


def qpos(env):
    return float(env.sim.data.get_joint_qpos("flat_stove_1_button"))


async def run_one(row, task_suite, args, client):
    task = task_suite.get_task(row["task_id"])
    env = make_env(task, args.seed)
    init_states = task_suite.get_task_init_states(row["task_id"])
    init_state = init_states[0].copy()
    obs = env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    await client.reset_all()

    frames = [np.asarray(obs["agentview_image"])[::-1, ::-1].copy()]
    states = [state8(obs)]
    qp = [qpos(env)]
    sims = [env.get_sim_state().copy()]
    ctrl = env.robots[0].controller
    ctrl_goal_pos = [ctrl.goal_pos.copy()]
    ctrl_goal_ori = [ctrl.goal_ori.copy()]
    ctrl_rel_ori = [ctrl.relative_ori.copy()]
    actions = []
    infer_calls = 0
    success = False
    gripper_state = LiberoGripperCommandState.from_obs(obs)

    for step in range(args.max_steps):
        if client.needs_recompute(0):
            raw_obs, _ = build_libero_raw_obs(
                obs=obs, task_description=row["instruction"], embodiment_type="libero"
            )
            await client.infer_batch([0], [raw_obs], [step])
            infer_calls += 1
        action_dict = client.get_cached_action(0)
        if action_dict is None:
            raise RuntimeError("policy returned no action")
        action = single_action_to_libero_action(action_dict, obs=obs, gripper_state=gripper_state)
        actions.append(np.asarray(action, np.float32))
        obs, reward, done, info = env.step(action)
        frames.append(np.asarray(obs["agentview_image"])[::-1, ::-1].copy())
        states.append(state8(obs))
        qp.append(qpos(env))
        sims.append(env.get_sim_state().copy())
        ctrl_goal_pos.append(ctrl.goal_pos.copy())
        ctrl_goal_ori.append(ctrl.goal_ori.copy())
        ctrl_rel_ori.append(ctrl.relative_ori.copy())
        if done or info.get("_done"):
            success = True
            break
        if (step + 1) % 50 == 0:
            print(f"[{row['task_id']}] step {step+1} qpos={qp[-1]:.3f}", flush=True)

    out_dir = args.output_dir / str(row["task_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "rollout.npz",
        frames=np.asarray(frames, np.uint8),
        state8=np.asarray(states, np.float32),
        qpos=np.asarray(qp, np.float32),
        sim_states=np.asarray(sims, np.float32),
        ctrl_goal_pos=np.asarray(ctrl_goal_pos, np.float32),
        ctrl_goal_ori=np.asarray(ctrl_goal_ori, np.float32),
        ctrl_rel_ori=np.asarray(ctrl_rel_ori, np.float32),
        actions=np.asarray(actions, np.float32),
        success=np.asarray([success], np.bool_),
        init_state=np.asarray(init_state, np.float32),
    )
    meta = {
        "task_id": int(row["task_id"]), "name": row["name"], "instruction": row["instruction"],
        "success": bool(success), "steps": len(actions), "infer_calls": infer_calls,
        "qpos_start": float(qp[0]), "qpos_end": float(qp[-1]), "qpos_max": float(np.max(qp)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    env.close()
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server_uri", default="ws://127.0.0.1:8899")
    ap.add_argument("--manifest", default=str(ROOT / "results/eval_plus_goal37/libero_plus_tasks.json"))
    ap.add_argument("--task_ids", default="577,578,580")
    ap.add_argument("--output_dir", default=str(ROOT / "results/g05_task9_action_scoring/rollouts"))
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--num_steps_wait", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text())
    wanted = [int(x) for x in args.task_ids.split(",")]
    by_id = {int(r["task_id"]): r for r in manifest["tasks"] if r["suite"] == "libero_goal"}
    rows = [by_id[i] for i in wanted]

    ensure_libero_config()
    from libero.libero import benchmark
    task_suite = benchmark.get_benchmark_dict()["libero_goal"]()

    async with MultiPolicyWSClient(args.server_uri, 1) as client:
        for row in rows:
            await run_one(row, task_suite, args, client)


if __name__ == "__main__":
    asyncio.run(main())
