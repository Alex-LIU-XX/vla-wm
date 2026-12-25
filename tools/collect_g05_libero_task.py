#!/usr/bin/env python3
"""Collect a small G0.5 rollout set on an arbitrary base LIBERO-Goal task.

Records the task joint qpos as the dense object-progress signal.  The world
model can then be fine-tuned on this new task while keeping the same raw 7D
OSC action interface.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")
os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "configs/libero_base_config")
BASE_LIBERO = "/mnt/shared/asset/libero/LIBERO"
if BASE_LIBERO in sys.path:
    sys.path.remove(BASE_LIBERO)
sys.path.insert(0, BASE_LIBERO)
G05 = Path("/root/workspace/GalaxeaVLA_dlc")
sys.path.insert(0, str(G05)); sys.path.insert(0, str(G05 / "src")); sys.path.insert(0, str(ROOT))

from experiments.libero.libero_eval_utils import (  # noqa: E402
    LIBERO_DUMMY_ACTION, LiberoGripperCommandState, build_libero_raw_obs,
    single_action_to_libero_action,
)
from scripts.utils.policy_ws_client import MultiPolicyWSClient  # noqa: E402


def state8(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate([
        obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"][:2],
    ]).astype(np.float32)


def make_env(task):
    import pathlib
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(7)
    return env


async def run_one(tid, init_id, args, client, task_suite, task):
    env = make_env(task)
    init_states = task_suite.get_task_init_states(args.task_index)
    init_state = init_states[int(init_id)].copy()
    obs = env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    await client.reset_all()

    joint = args.qpos_joint
    def qpos():
        return float(env.sim.data.get_joint_qpos(joint))

    frames = [np.asarray(obs["agentview_image"])[::-1, ::-1].copy()]
    states = [state8(obs)]
    qp = [qpos()]
    sims = [env.get_sim_state().copy()]
    ctrl = env.robots[0].controller
    ctrl_goal_pos = [ctrl.goal_pos.copy()]
    ctrl_goal_ori = [ctrl.goal_ori.copy()]
    ctrl_rel_ori = [ctrl.relative_ori.copy()]
    actions = []
    success = False
    infer_calls = 0
    gripper_state = LiberoGripperCommandState.from_obs(obs)

    for step in range(args.max_steps):
        if client.needs_recompute(0):
            raw_obs, _ = build_libero_raw_obs(
                obs=obs, task_description=args.instruction or task.language, embodiment_type="libero"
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
        qp.append(qpos())
        sims.append(env.get_sim_state().copy())
        ctrl_goal_pos.append(ctrl.goal_pos.copy())
        ctrl_goal_ori.append(ctrl.goal_ori.copy())
        ctrl_rel_ori.append(ctrl.relative_ori.copy())
        if done or info.get("_done"):
            success = True
            break
        if (step + 1) % 50 == 0:
            print(f"[task0 init {init_id}] step {step+1} qpos={qp[-1]:.4f}", flush=True)

    out_dir = args.output_dir / f"{args.task_index}_{init_id}"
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
        "task_index": args.task_index, "task_language": task.language,
        "instruction": args.instruction or task.language, "init_id": int(init_id),
        "joint": joint, "success": bool(success), "steps": len(actions),
        "infer_calls": infer_calls, "qpos_start": float(qp[0]), "qpos_end": float(qp[-1]),
        "qpos_min": float(np.min(qp)), "qpos_max": float(np.max(qp)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    env.close()
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server_uri", default="ws://127.0.0.1:8899")
    ap.add_argument("--task_index", type=int, default=0)
    ap.add_argument("--instruction", default="")
    ap.add_argument("--qpos_joint", default="wooden_cabinet_1_middle_level")
    ap.add_argument("--init_ids", default="0")
    ap.add_argument("--output_dir", default=str(ROOT / "results/g05_task0_fewshot/rollouts"))
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--num_steps_wait", type=int, default=10)
    args = ap.parse_args()
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from libero.libero import benchmark
    task_suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = task_suite.get_task(args.task_index)
    print(f"[env] task{args.task_index}={task.language} bddl={task.bddl_file}", flush=True)
    async with MultiPolicyWSClient(args.server_uri, 1) as client:
        for init_id in [int(x) for x in args.init_ids.split(",")]:
            await run_one(args.task_index, init_id, args, client, task_suite, task)


if __name__ == "__main__":
    asyncio.run(main())
