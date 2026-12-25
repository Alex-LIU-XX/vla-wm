#!/usr/bin/env python3
"""G0.5 task9 closed-loop replay: baseline greedy vs world-model MPC."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/workspace/wm_robust_vla")
# IMPORTANT: force the *base* LIBERO task order (task 7 = turn_on_the_stove).
# eval_plus_env.sh points config/PYTHONPATH at LIBERO-plus, where task 7 is a
# different task and success is not the stove knob.
os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "configs/libero_base_config")
BASE_LIBERO = "/mnt/shared/asset/libero/LIBERO"
if BASE_LIBERO in sys.path:
    sys.path.remove(BASE_LIBERO)
sys.path.insert(0, BASE_LIBERO)
G05 = Path("/root/workspace/GalaxeaVLA_dlc")
sys.path.insert(0, str(G05)); sys.path.insert(0, str(G05 / "src")); sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src/vjepa2_code")); sys.path.insert(0, str(ROOT / "tools"))

from experiments.libero.libero_eval_utils import (  # noqa: E402
    LIBERO_DUMMY_ACTION, LiberoGripperCommandState, build_libero_raw_obs,
    single_action_to_libero_action,
)
from scripts.utils.policy_ws_client import MultiPolicyWSClient  # noqa: E402
from prepare_task9_v31_data import state7_from_state8  # noqa: E402

DEV = "cuda"
BASE = ROOT / "results/g05_task9_action_scoring"
META = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta.json")
DEMO = ROOT / "data/task9_demo_actions.npz"
TASK9 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
C2 = "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_dev_seed0_last.pt"
VJ = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"


def make_env(task):
    import pathlib
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(7)
    return env


def state8(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"][:2]]).astype(np.float32)


def qpos(env, joint="flat_stove_1_button"):
    return float(env.sim.data.get_joint_qpos(joint))


class WorldModelScorer:
    def __init__(self, checkpoint=C2, action_stats_json=""):
        from src.hub.backbones import vjepa2_ac_vit_giant, _clean_backbone_key
        from src.models.ac_value_predictor_v31 import ACValuePredictorV31
        import src.models.utils.modules as _vj_mod
        orig = _vj_mod.rotate_queries_or_keys
        _vj_mod.rotate_queries_or_keys = lambda x, pos: orig(x, pos.to(x.dtype))
        enc, _ = vjepa2_ac_vit_giant(pretrained=False)
        st = torch.load(VJ, map_location="cpu", weights_only=False)
        enc.load_state_dict(_clean_backbone_key(st["encoder"]), strict=False)
        self.enc = enc.cuda().eval().to(torch.bfloat16)
        _, base = vjepa2_ac_vit_giant(pretrained=False)
        self.model = ACValuePredictorV31(base).to(DEV)
        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
        self.model.load_state_dict(sd, strict=False); self.model.eval()
        meta = json.loads(META.read_text())
        self.am = np.asarray(meta["action_mean"], np.float32); self.ast = np.asarray(meta["action_std"], np.float32)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV)[None, :, None, None].to(torch.bfloat16)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV)[None, :, None, None].to(torch.bfloat16)
        # raw-action statistics used to normalize the raw OSC action input
        if action_stats_json:
            cfg = json.loads(Path(action_stats_json).read_text())
            self.raw_mean = np.asarray(cfg["action_mean"], np.float32)
            self.raw_std = np.maximum(np.asarray(cfg["action_std"], np.float32), 1e-6)
        else:
            D = np.load(DEMO); ep = np.load(TASK9 / "episode.npy").astype(np.int64); acts = []
            for e in range(383, 433):
                a = D[f"ep{e}_a"].copy().astype(np.float32); a[:, 6] = 1 - 2 * a[:, 6]; acts.append(a)
            acts = np.concatenate(acts); tr = np.isin(ep, range(383, 428))
            self.raw_mean = acts[tr].mean(0); self.raw_std = np.maximum(acts[tr].std(0), 1e-6)

    @torch.no_grad()
    def feature(self, img):
        x = torch.from_numpy(np.ascontiguousarray(img)).to(DEV).float() / 255.0
        x = x.permute(2, 0, 1).unsqueeze(0)
        x = (x - self.mean) / self.std
        x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.enc(x).float()
        return y[0]

    @torch.no_grad()
    def score(self, feat, s7, raw_actions):
        B = len(raw_actions)
        v = feat.unsqueeze(0).repeat(B, 1, 1)
        s = torch.from_numpy(s7.astype(np.float32)).to(DEV).unsqueeze(0).repeat(B, 1)
        a = torch.from_numpy(raw_actions.astype(np.float32)).to(DEV)
        an = torch.from_numpy(((raw_actions - self.raw_mean) / self.raw_std).astype(np.float32)).to(DEV)
        z = self.model.encode(v, s)
        _, outs = self.model.rollout(z, [a], [an], torch.full((B,), 10, device=DEV, dtype=torch.long))
        return outs[0]["value_next"].view(-1).cpu().numpy().astype(np.float32)


def candidate_actions(chunk, obs, n=5):
    """Turn a policy chunk into n local pose variants, all with held gripper."""
    pose = np.asarray(chunk["right_ee_pose"], np.float32)[:10].copy()
    variants = [pose.copy()]
    for scale in (0.85, 1.15):
        p = pose.copy(); p[:, :3] *= scale; variants.append(p)
    for scale in (0.85, 1.15):
        p = pose.copy(); p[:, 3:6] *= scale; variants.append(p)
    # keep n
    variants = variants[:n]
    out = []
    for p in variants:
        g = LiberoGripperCommandState.from_obs(obs)
        acts = []
        for t in range(10):
            d = {"right_ee_pose": p[t]}
            acts.append(single_action_to_libero_action(d, obs=obs, gripper_state=g))
        out.append(np.asarray(acts, np.float32))
    return np.asarray(out, np.float32)


def actions_from_chunk(chunk, obs):
    g = LiberoGripperCommandState.from_obs(obs)
    pose = np.asarray(chunk["right_ee_pose"], np.float32)
    acts = []
    for t in range(min(10, len(pose))):
        acts.append(single_action_to_libero_action({"right_ee_pose": pose[t]}, obs=obs, gripper_state=g))
    return np.asarray(acts, np.float32)


async def run_episode(tid, init_state, args, client, scorer):
    from libero.libero import benchmark
    task_suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = task_suite.get_task(args.task_index)
    print(f"[env] task{args.task_index}={task.language} bddl={task.bddl_file} init={tid}", flush=True)
    env = make_env(task)
    obs = env.reset(); obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    await client.reset_all()
    success = False; qs = [qpos(env, args.qpos_joint)]; choices = []; scores_log = []
    policy_steps = 0
    while policy_steps < args.max_steps and not success:
        raw_obs, _ = build_libero_raw_obs(
            obs=obs, task_description=args.task_description or task.language, embodiment_type="libero"
        )
        await client.infer_batch([0], [raw_obs], [policy_steps])
        chunk = client.action_chunks[0]
        if args.mode == "baseline":
            chosen = actions_from_chunk(chunk, obs); choice = 0; ps = None
        elif args.mode == "fixed":
            cand = candidate_actions(chunk, obs, args.n_candidates)
            choice = int(args.fixed_choice)
            chosen = cand[choice]; ps = None
        else:
            cand = candidate_actions(chunk, obs, args.n_candidates)
            img = np.asarray(obs["agentview_image"])[::-1, ::-1].copy()
            feat = scorer.feature(img)
            s7 = state7_from_state8(state8(obs)[None])[0]
            ps = scorer.score(feat, s7, cand)
            choice = int(np.argmax(ps))
            chosen = cand[choice]
            scores_log.append({"step": policy_steps, "scores": ps.tolist(), "choice": choice})
        choices.append(choice)
        for k in range(len(chosen)):
            obs, _, done, _ = env.step(chosen[k].tolist())
            qs.append(qpos(env, args.qpos_joint)); policy_steps += 1
            if done:
                success = True; break
        print(f"[{args.mode}] {tid} step={policy_steps} qpos={qs[-1]:.3f} choice={choice}", flush=True)
    env.close()
    return {"task_id": tid, "mode": args.mode, "success": bool(success), "steps": len(qs) - 1,
            "qpos_end": qs[-1], "qpos_max": max(qs), "qpos": qs, "choices": choices, "scores": scores_log}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "mpc", "fixed"], default="baseline")
    ap.add_argument("--fixed_choice", type=int, default=2)
    ap.add_argument("--task_ids", default="577,578,580")
    ap.add_argument("--task_index", type=int, default=7)
    ap.add_argument("--task_description", default="")
    ap.add_argument("--qpos_joint", default="flat_stove_1_button")
    ap.add_argument("--checkpoint", default=C2)
    ap.add_argument("--action_stats_json", default="")
    ap.add_argument("--server_uri", default="ws://127.0.0.1:8899")
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--num_steps_wait", type=int, default=10)
    ap.add_argument("--n_candidates", type=int, default=5)
    ap.add_argument("--init_mode", choices=["base", "npz"], default="base")
    ap.add_argument("--out_dir", default=str(BASE / "mpc_vs_baseline"))
    args = ap.parse_args(); Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.init_mode == "base":
        from libero.libero import benchmark
        ts = benchmark.get_benchmark_dict()["libero_goal"]()
        init_arr = ts.get_task_init_states(args.task_index)
        get_init = lambda tid: init_arr[int(tid)]
    else:
        init = np.load(BASE / "init_states.npz"); get_init = lambda tid: init[str(tid)]
    scorer = (WorldModelScorer(args.checkpoint, args.action_stats_json)
              if args.mode == "mpc" else None)
    results = []
    async with MultiPolicyWSClient(args.server_uri, 1) as client:
        for tid in [int(x) for x in args.task_ids.split(",")]:
            r = await run_episode(tid, get_init(tid), args, client, scorer); results.append(r)
            (Path(args.out_dir) / f"{args.mode}_{tid}.json").write_text(json.dumps(r, indent=2))
            print("RESULT", json.dumps({k: v for k, v in r.items() if k not in ("qpos", "choices", "scores")}), flush=True)
    (Path(args.out_dir) / f"{args.mode}_summary.json").write_text(json.dumps([
        {k: v for k, v in r.items() if k not in ("qpos", "choices", "scores")} for r in results], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
