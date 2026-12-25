#!/usr/bin/env python3
"""Evaluate the task-9 structured-latent VJEPA-AR value model.

Reports visual-latent, state-delta, value, reward and cumulative-reward
metrics for K=1/2/3.  It also saves representative p0..p3 curves for the five
validation episodes (start of episode, L=24, K=3).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor import (  # noqa: E402
    ACValuePredictor,
    euler_to_matrix,
    state_delta,
)

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
MIN_L, MAX_L = 10, 32


def windows_by_k_l(episodes, lengths, offsets, K):
    out = {}
    for L in range(MIN_L, MAX_L + 1):
        rows = []
        for e in episodes:
            n = lengths[e] - K * L
            if n > 0:
                o = offsets[e]
                rows.extend(range(o, o + n))
        out[L] = np.asarray(rows, dtype=np.int64)
    return out


def sample_val_set(sets, per_l, rng):
    starts, Ls = [], []
    for L in range(MIN_L, MAX_L + 1):
        arr = sets[L]
        if len(arr) == 0:
            continue
        n = min(per_l, len(arr))
        idx = rng.choice(len(arr), size=n, replace=False)
        starts.extend(arr[idx].tolist())
        Ls.extend([L] * n)
    return np.asarray(starts, np.int64), np.asarray(Ls, np.int64)


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictor(base).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return float("nan"), float("nan")
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def reg_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if len(pred) == 0:
        return {"n": 0}
    pr, sr = corr(pred, true)
    return {
        "n": int(len(pred)),
        "mae": float(np.mean(np.abs(pred - true))),
        "rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
        "pearson": pr,
        "spearman": sr,
        "mean_pred": float(np.mean(pred)),
        "mean_true": float(np.mean(true)),
    }


def rot_geodesic_deg(pred_state, true_state):
    Rp = euler_to_matrix(pred_state[..., 3:6])
    Rt = euler_to_matrix(true_state[..., 3:6])
    rel = torch.swapaxes(Rp, -1, -2) @ Rt
    tr = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    c = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.acos(c) * (180.0 / math.pi)


@torch.no_grad()
def eval_k(model, K, starts, Ls, action_n, state, progress, feats, batch_size, autocast):
    Btot = len(starts)
    rec = {
        "p0_pred": [], "p0_true": [],
        "p_pred": {k: [] for k in range(1, K + 1)},
        "p_true": {k: [] for k in range(1, K + 1)},
        "reward_pred": {k: [] for k in range(1, K + 1)},
        "reward_true": {k: [] for k in range(1, K + 1)},
        "cum_pred": {k: [] for k in range(1, K + 1)},
        "cum_true": {k: [] for k in range(1, K + 1)},
        "delta_pred": {k: [] for k in range(1, K + 1)},
        "delta_true": {k: [] for k in range(1, K + 1)},
        "state_pred": {k: [] for k in range(1, K + 1)},
        "state_true": {k: [] for k in range(1, K + 1)},
        "visual_l1": {k: [] for k in range(1, K + 1)},
        "visual_mse": {k: [] for k in range(1, K + 1)},
        "visual_persist_mse": {k: [] for k in range(1, K + 1)},
        "visual_persist_l1": {k: [] for k in range(1, K + 1)},
        "next_pos_mae": {k: [] for k in range(1, K + 1)},
        "next_rot_deg": {k: [] for k in range(1, K + 1)},
        "next_grip_mae": {k: [] for k in range(1, K + 1)},
    }
    for i in range(0, Btot, batch_size):
        st = starts[i:i + batch_size]
        ll = Ls[i:i + batch_size]
        B = len(st)
        s0 = torch.from_numpy(state[st]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
        p0_t = torch.from_numpy(progress[st]).to(DEV).float()
        lengths = torch.from_numpy(ll).to(DEV).long()
        acts = []
        for k in range(1, K + 1):
            aa = torch.zeros(B, 32, 7, dtype=torch.float32)
            for j, (s, L) in enumerate(zip(st, ll)):
                aa[j, :L] = torch.from_numpy(np.asarray(action_n[s + (k - 1) * L: s + k * L])).float()
            acts.append(aa.to(DEV))
        with autocast():
            p0_pred, outs = model.rollout(v0, s0, acts, lengths)
        p0_pred = p0_pred.view(-1).float().cpu().numpy()
        rec["p0_pred"].extend(p0_pred.tolist())
        rec["p0_true"].extend(p0_t.cpu().numpy().tolist())
        p_prev_pred = torch.from_numpy(p0_pred).to(DEV)
        p_prev_true = p0_t
        for k in range(1, K + 1):
            out = outs[k - 1]
            target_idx = st + k * ll
            prev_idx = st + (k - 1) * ll
            v_target = F.layer_norm(torch.from_numpy(np.asarray(feats[target_idx])).to(DEV).float(), (1408,))
            v_prev_true = F.layer_norm(torch.from_numpy(np.asarray(feats[prev_idx])).to(DEV).float(), (1408,))
            s_prev_true = torch.from_numpy(state[prev_idx]).to(DEV).float()
            s_true = torch.from_numpy(state[target_idx]).to(DEV).float()
            p_true = torch.from_numpy(progress[target_idx]).to(DEV).float()
            d_true = state_delta(s_prev_true, s_true)
            v_pred = out["visual"].float()
            s_pred = out["state"].float()
            d_pred = out["delta"].float()
            p_pred = out["value_next"].view(-1).float()

            rec["p_pred"][k].extend(p_pred.cpu().numpy().tolist())
            rec["p_true"][k].extend(p_true.cpu().numpy().tolist())
            rec["reward_pred"][k].extend((p_pred - p_prev_pred).cpu().numpy().tolist())
            rec["reward_true"][k].extend((p_true - p_prev_true).cpu().numpy().tolist())
            rec["cum_pred"][k].extend((p_pred - torch.from_numpy(p0_pred).to(DEV)).cpu().numpy().tolist())
            rec["cum_true"][k].extend((p_true - p0_t).cpu().numpy().tolist())
            rec["delta_pred"][k].extend(d_pred.cpu().numpy().tolist())
            rec["delta_true"][k].extend(d_true.cpu().numpy().tolist())
            rec["state_pred"][k].extend(s_pred.cpu().numpy().tolist())
            rec["state_true"][k].extend(s_true.cpu().numpy().tolist())
            rec["visual_l1"][k].extend((v_pred - v_target).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["visual_mse"][k].extend(((v_pred - v_target) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["visual_persist_mse"][k].extend(((v_prev_true - v_target) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["visual_persist_l1"][k].extend((v_prev_true - v_target).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["next_pos_mae"][k].extend((s_pred[:, :3] - s_true[:, :3]).abs().mean(1).cpu().numpy().tolist())
            rec["next_rot_deg"][k].extend(rot_geodesic_deg(s_pred, s_true).cpu().numpy().tolist())
            rec["next_grip_mae"][k].extend((s_pred[:, 6] - s_true[:, 6]).abs().cpu().numpy().tolist())
            p_prev_pred = p_pred
            p_prev_true = p_true
    return rec


def summarize_k(rec, K):
    out = {}
    out["n_windows"] = len(rec["p0_pred"])
    out["current"] = reg_metrics(rec["p0_pred"], rec["p0_true"])
    fut_pred = np.concatenate([np.asarray(rec["p_pred"][k]) for k in range(1, K + 1)])
    fut_true = np.concatenate([np.asarray(rec["p_true"][k]) for k in range(1, K + 1)])
    out["future"] = reg_metrics(fut_pred, fut_true)
    rp = np.concatenate([np.asarray(rec["reward_pred"][k]) for k in range(1, K + 1)])
    rt = np.concatenate([np.asarray(rec["reward_true"][k]) for k in range(1, K + 1)])
    cp = np.concatenate([np.asarray(rec["cum_pred"][k]) for k in range(1, K + 1)])
    ct = np.concatenate([np.asarray(rec["cum_true"][k]) for k in range(1, K + 1)])
    out["reward"] = reg_metrics(rp, rt)
    out["reward"]["zero_mae"] = float(np.mean(np.abs(rt)))
    out["cum"] = reg_metrics(cp, ct)
    out["cum"]["zero_mae"] = float(np.mean(np.abs(ct)))
    out["visual"] = {
        k: {
            "l1": float(np.mean(rec["visual_l1"][k])),
            "mse": float(np.mean(rec["visual_mse"][k])),
            "persist_mse": float(np.mean(rec["visual_persist_mse"][k])),
            "persist_l1": float(np.mean(rec["visual_persist_l1"][k])),
        }
        for k in range(1, K + 1)
    }
    out["state"] = {}
    for k in range(1, K + 1):
        dp = np.asarray(rec["delta_pred"][k])
        dt = np.asarray(rec["delta_true"][k])
        out["state"][k] = {
            "delta_mae": float(np.mean(np.abs(dp - dt))),
            "delta_xyz_mae": float(np.mean(np.abs(dp[:, :3] - dt[:, :3]))),
            "delta_rot_mae": float(np.mean(np.abs(dp[:, 3:6] - dt[:, 3:6]))),
            "delta_gripper_mae": float(np.mean(np.abs(dp[:, 6] - dt[:, 6]))),
            "next_pos_mae": float(np.mean(rec["next_pos_mae"][k])),
            "next_rot_deg": float(np.mean(rec["next_rot_deg"][k])),
            "next_gripper_mae": float(np.mean(rec["next_grip_mae"][k])),
            "zero_delta_mae": float(np.mean(np.abs(dt))),
        }
    # aggregate state over all k
    out["state_aggregate"] = {
        "delta_mae": float(np.mean([out["state"][k]["delta_mae"] for k in range(1, K + 1)])),
        "delta_xyz_mae": float(np.mean([out["state"][k]["delta_xyz_mae"] for k in range(1, K + 1)])),
        "delta_rot_mae": float(np.mean([out["state"][k]["delta_rot_mae"] for k in range(1, K + 1)])),
        "delta_gripper_mae": float(np.mean([out["state"][k]["delta_gripper_mae"] for k in range(1, K + 1)])),
        "next_pos_mae": float(np.mean([out["state"][k]["next_pos_mae"] for k in range(1, K + 1)])),
        "next_rot_deg": float(np.mean([out["state"][k]["next_rot_deg"] for k in range(1, K + 1)])),
        "next_gripper_mae": float(np.mean([out["state"][k]["next_gripper_mae"] for k in range(1, K + 1)])),
        "zero_delta_mae": float(np.mean([out["state"][k]["zero_delta_mae"] for k in range(1, K + 1)])),
    }
    # per-step aggregate metrics (future progress, reward, cum)
    out["steps"] = {}
    for k in range(1, K + 1):
        out["steps"][k] = {
            "progress": reg_metrics(rec["p_pred"][k], rec["p_true"][k]),
            "reward": reg_metrics(rec["reward_pred"][k], rec["reward_true"][k]),
            "cum": reg_metrics(rec["cum_pred"][k], rec["cum_true"][k]),
            "visual": out["visual"][k],
            "state": out["state"][k],
        }
    # all-step visual delta-R2 (window-weighted)
    mse = np.concatenate([np.asarray(rec["visual_mse"][k]) for k in range(1, K + 1)])
    pmse = np.concatenate([np.asarray(rec["visual_persist_mse"][k]) for k in range(1, K + 1)])
    out["visual_aggregate"] = {
        "l1": float(np.mean(np.concatenate([np.asarray(rec["visual_l1"][k]) for k in range(1, K + 1)]))),
        "mse": float(mse.mean()),
        "persist_mse": float(pmse.mean()),
        "persist_l1": float(np.mean(np.concatenate([np.asarray(rec["visual_persist_l1"][k]) for k in range(1, K + 1)]))),
        "delta_r2_vs_persistence": float(1.0 - mse.mean() / pmse.mean()),
    }
    return out



@torch.no_grad()
def dense_current(model, state, progress, feats, idx, batch=32):
    """Score every validation frame with the current-latent value head."""
    pred, true = [], []
    for i in range(0, len(idx), batch):
        ids = idx[i:i + batch]
        v = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        s = torch.from_numpy(state[ids]).to(DEV).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model.score(v, state=s).view(-1).float()
        pred.extend(p.cpu().numpy().tolist())
        true.extend(progress[ids].astype(float).tolist())
    return reg_metrics(pred, true)


@torch.no_grad()
def episode_curves(model, episodes, offsets, lengths, action_n, state, progress, feats,
                   L=24, K=3, autocast=None):
    starts = np.asarray([offsets[e] for e in episodes], np.int64)
    Ls = np.full(len(episodes), L, np.int64)
    B = len(starts)
    s0 = torch.from_numpy(state[starts]).to(DEV).float()
    v0 = torch.from_numpy(np.asarray(feats[starts])).to(DEV).float()
    lengths_t = torch.from_numpy(Ls).to(DEV).long()
    acts = []
    for k in range(1, K + 1):
        aa = torch.zeros(B, 32, 7, dtype=torch.float32)
        for j, st in enumerate(starts):
            aa[j, :L] = torch.from_numpy(np.asarray(action_n[st + (k - 1) * L: st + k * L])).float()
        acts.append(aa.to(DEV))
    with autocast():
        p0, outs = model.rollout(v0, s0, acts, lengths_t)
    pred = [p0.view(-1).float().cpu().numpy()]
    for out in outs:
        pred.append(out["value_next"].view(-1).float().cpu().numpy())
    pred = np.stack(pred, 1)  # [N, K+1]
    res = {}
    for i, e in enumerate(episodes):
        o = offsets[e]
        n = lengths[e]
        frames = [int(k * L) for k in range(K + 1)]
        res[str(e)] = {
            "offset": int(o),
            "length": int(n),
            "L": int(L),
            "K": int(K),
            "frames": frames,
            "true_progress": progress[o + np.asarray(frames)].astype(float).tolist(),
            "pred_progress": pred[i].astype(float).tolist(),
            "episode_progress": progress[o:o + n].astype(float).tolist(),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-l", type=int, default=8)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--episode-l", type=int, default=24)
    ap.add_argument("--episode-k", type=int, default=3)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action7.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        lengths[e] = int(len(ids))
        offsets[e] = int(ids[0])
    tr = np.isin(ep, TRAIN_EPS)
    action_mean = action[tr].mean(0).astype(np.float32)
    action_std = np.maximum(action[tr].std(0).astype(np.float32), 1e-4)
    action_n = (action - action_mean) / action_std
    sets = {K: windows_by_k_l(VAL_EPS, lengths, offsets, K) for K in (1, 2, 3)}
    rng = np.random.default_rng(1234)
    vals = {}
    use_per_l = 10**9 if args.all else args.per_l
    for K in (1, 2, 3):
        s, l = sample_val_set(sets[K], use_per_l, rng)
        vals[K] = (s, l)
        print(f"K={K} windows", len(s), flush=True)

    model = load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    t0 = time.time()
    metrics = {
        "checkpoint": args.checkpoint,
        "per_l": "all" if args.all else args.per_l,
        "batch": args.batch,
        "val_eps": VAL_EPS,
        "train_eps": TRAIN_EPS,
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
        "K": {},
    }
    for K in (1, 2, 3):
        s, l = vals[K]
        print(f"eval K={K} windows={len(s)}", flush=True)
        rec = eval_k(model, K, s, l, action_n, state, progress, feats, args.batch, autocast)
        metrics["K"][str(K)] = summarize_k(rec, K)
        print(f"K={K} done sec={time.time()-t0:.0f}", flush=True)
    val_idx = np.where(np.isin(ep, VAL_EPS))[0]
    metrics["dense_current"] = dense_current(model, state, progress, feats, val_idx)
    print("dense current", metrics["dense_current"], flush=True)
    metrics["episode_curves"] = episode_curves(
        model, VAL_EPS, offsets, lengths, action_n, state, progress, feats,
        L=args.episode_l, K=args.episode_k, autocast=autocast,
    )
    metrics["elapsed_sec"] = time.time() - t0
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    print("wrote", args.out, "sec", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
