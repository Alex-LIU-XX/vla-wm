#!/usr/bin/env python3
"""Task-parallel LIBERO-plus rollout client for GalaxeaVLA batched policy server.

Each batch of ``--num_parallel`` tasks gets one vectorized env (one env per task)
and one WebSocket connection per env. One episode is run per task, using the first
initial state of the official LIBERO-plus task. Instructions and categories come
from the pinned LIBERO-plus manifest.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

from experiments.libero.libero_eval_utils import (
    LIBERO_DUMMY_ACTION,
    LIBERO_ENV_RESOLUTION,
    LiberoGripperCommandState,
    build_libero_raw_obs,
    ensure_libero_config,
    get_max_steps,
    single_action_to_libero_action,
)
from experiments.libero.libero_vector_env import LiberoAsyncVectorEnv
from scripts.utils.policy_ws_client import MultiPolicyWSClient

logger = logging.getLogger(__name__)


def _json_default(obj: Any):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _digest_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _make_env_fn(task, resolution: int, seed: int):
    ensure_libero_config()
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import pathlib

    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )

    def _fn():
        env = OffScreenRenderEnv(
            bddl_file_name=str(task_bddl_file),
            camera_heights=resolution,
            camera_widths=resolution,
        )
        env.seed(seed)
        return env

    return _fn


async def _run_batch(
    rows: list[dict[str, Any]],
    task_suite,
    task_descriptions: list[str],
    max_steps: int,
    num_steps_wait: int,
    client: MultiPolicyWSClient,
    env_resolution: int,
    seed: int,
) -> list[dict[str, Any]]:
    n = len(rows)
    tasks = [task_suite.get_task(row["task_id"]) for row in rows]
    env_fns = [_make_env_fn(task, env_resolution, seed) for task in tasks]
    vec_env = await asyncio.to_thread(
        LiberoAsyncVectorEnv,
        env_fns=env_fns,
        dummy_env_fn=env_fns[0],
    )

    try:
        init_states = []
        for row in rows:
            states = task_suite.get_task_init_states(row["task_id"])
            if states is None or len(states) < 1:
                raise RuntimeError(f"Task {row['task_id']} has no initial state")
            init_states.append(states[0])

        # Fresh server-side wrapper state for every connection before each batch.
        await client.reset_all()
        await asyncio.to_thread(vec_env.reset)
        per_env_obs = list(await asyncio.to_thread(vec_env.set_init_state_each, init_states))

        active = [True] * n
        success = [False] * n
        policy_steps = [0] * n
        infer_calls = [0] * n

        # Release objects / let the simulator settle. These are dummy actions only.
        for _ in range(num_steps_wait):
            mask = [active[i] for i in range(n)]
            if not any(mask):
                break
            obs_batch, _, _, infos = await asyncio.to_thread(
                vec_env.step_selective, mask, [LIBERO_DUMMY_ACTION] * n
            )
            for i in range(n):
                if not mask[i]:
                    continue
                if obs_batch[i] is not None:
                    per_env_obs[i] = obs_batch[i]
                if infos[i].get("_done"):
                    success[i] = True
                    active[i] = False

        gripper_states = [
            LiberoGripperCommandState.from_obs(per_env_obs[i]) for i in range(n)
        ]
        progress = tqdm(total=n * max_steps, desc=f"batch({n})", leave=False)

        while any(active):
            for i in range(n):
                if active[i] and policy_steps[i] >= max_steps:
                    success[i] = False
                    active[i] = False

            if not any(active):
                break

            recompute = [
                i for i in range(n) if active[i] and client.needs_recompute(i)
            ]
            if recompute:
                raw_obs_list = []
                current_steps = []
                for i in recompute:
                    raw_obs, _ = build_libero_raw_obs(
                        obs=per_env_obs[i],
                        task_description=task_descriptions[i],
                        embodiment_type="libero",
                    )
                    raw_obs_list.append(raw_obs)
                    current_steps.append(policy_steps[i])
                await client.infer_batch(recompute, raw_obs_list, current_steps)
                for i in recompute:
                    infer_calls[i] += 1

            mask = [False] * n
            actions = [LIBERO_DUMMY_ACTION] * n
            for i in range(n):
                if not active[i]:
                    continue
                action = client.get_cached_action(i)
                if action is None:
                    raise RuntimeError(f"env {i} has no cached action after recompute")
                actions[i] = single_action_to_libero_action(
                    action,
                    obs=per_env_obs[i],
                    gripper_state=gripper_states[i],
                )
                mask[i] = True

            obs_batch, _, _, infos = await asyncio.to_thread(
                vec_env.step_selective, mask, actions
            )
            for i in range(n):
                if not mask[i]:
                    continue
                if obs_batch[i] is not None:
                    per_env_obs[i] = obs_batch[i]
                policy_steps[i] += 1
                progress.update(1)
                if infos[i].get("_done"):
                    success[i] = True
                    active[i] = False

        progress.close()
        results = []
        for i, row in enumerate(rows):
            results.append(
                {
                    "suite": row["suite"],
                    "task_id": row["task_id"],
                    "name": row["name"],
                    "episode_id": 0,
                    "instruction": row["instruction"],
                    "success": bool(success[i]),
                    "steps": int(policy_steps[i]),
                    "infer_calls": int(infer_calls[i]),
                    "category": row["category"],
                    "difficulty_level": row.get("difficulty_level"),
                    "manifest_sha256": row["_manifest_sha256"],
                }
            )
        return results
    finally:
        save_dir = os.environ.get("SAVE_FINAL_OBS_DIR")
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            for i, row in enumerate(rows):
                obs = per_env_obs[i] if i < len(per_env_obs) else None
                if obs is None: continue
                try:
                    img = np.asarray(obs["agentview_image"])[::-1, ::-1]
                    wri = np.asarray(obs["robot0_eye_in_hand_image"])[::-1, ::-1]
                    Image.fromarray(np.ascontiguousarray(img)).save(os.path.join(save_dir, f"{row['task_id']}_ext.png"))
                    Image.fromarray(np.ascontiguousarray(wri)).save(os.path.join(save_dir, f"{row['task_id']}_wrist.png"))
                    np.savez_compressed(os.path.join(save_dir, f"{row['task_id']}.npz"), ext=img, wrist=wri, success=bool(success[i]), steps=int(policy_steps[i]), instruction=row['instruction'])
                except Exception as e:
                    logger.warning("Failed saving obs for %s: %s", row["task_id"], e)
        await asyncio.to_thread(vec_env.close)


async def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    manifest_sha = _digest_file(manifest_path)
    if args.selection:
        selection_obj = json.loads(Path(args.selection).read_text())
        selected_ids = set(int(x) for x in selection_obj.get(args.suite, []))
    else:
        selected_ids = None

    rows = [
        {**row, "_manifest_sha256": manifest_sha}
        for row in manifest["tasks"]
        if row["suite"] == args.suite and (selected_ids is None or row["task_id"] in selected_ids)
    ]
    if args.max_tasks:
        rows = rows[: args.max_tasks]
    if not rows:
        raise RuntimeError(f"No tasks selected for suite {args.suite}")

    ensure_libero_config()
    from libero.libero import benchmark

    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    max_steps = get_max_steps(args.suite)
    task_descriptions = [row["instruction"] for row in rows]

    out_dir = Path(args.output_dir) / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"
    if episodes_path.exists():
        raise ValueError(f"Refusing to overwrite existing results: {episodes_path}")

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    all_results: list[dict[str, Any]] = []
    async with MultiPolicyWSClient(
        args.server_uri, args.num_parallel, timeout_s=args.timeout_s
    ) as client:
        logger.info(
            "Connected %s: %d connections, suite=%s, tasks=%d",
            args.server_uri,
            args.num_parallel,
            args.suite,
            len(rows),
        )
        with episodes_path.open("w", encoding="utf-8") as f:
            for start in range(0, len(rows), args.num_parallel):
                batch = rows[start : start + args.num_parallel]
                batch_desc = [row["instruction"] for row in batch]
                logger.info(
                    "suite=%s batch %d/%d tasks %s..%s",
                    args.suite,
                    start // args.num_parallel + 1,
                    (len(rows) + args.num_parallel - 1) // args.num_parallel,
                    batch[0]["task_id"],
                    batch[-1]["task_id"],
                )
                results = await _run_batch(
                    rows=batch,
                    task_suite=task_suite,
                    task_descriptions=batch_desc,
                    max_steps=max_steps,
                    num_steps_wait=args.num_steps_wait,
                    client=client,
                    env_resolution=args.env_resolution,
                    seed=args.seed,
                )
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                all_results.extend(results)
                done = len(all_results)
                succ = sum(1 for r in all_results if r["success"])
                logger.info(
                    "suite=%s progress %d/%d successes=%d rate=%.4f",
                    args.suite,
                    done,
                    len(rows),
                    succ,
                    succ / done,
                )

    finished = time.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "suite": args.suite,
        "started_at": started,
        "finished_at": finished,
        "tasks_selected": len(rows),
        "episodes": len(all_results),
        "successes": sum(1 for r in all_results if r["success"]),
        "success_rate": (
            sum(1 for r in all_results if r["success"]) / len(all_results)
            if all_results
            else 0.0
        ),
        "output": str(out_dir),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--server_uri", default="ws://127.0.0.1:12346")
    p.add_argument("--manifest", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--selection", default=None, help="Optional JSON {suite: [task_id, ...]}")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_parallel", type=int, default=10)
    p.add_argument("--num_steps_wait", type=int, default=10)
    p.add_argument("--env_resolution", type=int, default=LIBERO_ENV_RESOLUTION)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--timeout_s", type=float, default=300.0)
    p.add_argument("--max_tasks", type=int, default=None)
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = asyncio.run(evaluate(args))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
