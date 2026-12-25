#!/usr/bin/env python3
"""Evaluate the deterministic-state v2 model: K=0..6, all valid windows."""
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

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v2 import ACValuePredictorV2  # noqa: E402
import evaluate_task9_vjepa_value as E1  # noqa: E402

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
MIN_L, MAX_L = 10, 32
K_MAX = 6


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV2(base).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def dense_current(model, state, progress, feats, idx, batch=32, autocast=None):
    pred, true = [], []
    for i in range(0, len(idx), batch):
        ids = idx[i:i + batch]
        v = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        s = torch.from_numpy(state[ids]).to(DEV).float()
        with autocast():
            p = model.score(v, state=s).view(-1).float()
        pred.extend(p.cpu().numpy().tolist())
        true.extend(progress[ids].astype(float).tolist())
    return E1.reg_metrics(pred, true)


@torch.no_grad()
def eval_k(model, K, starts, Ls, action, action_norm, state, progress, feats, batch_size, autocast):
    rec = {
        "p0_pred": [], "p0_true": [],
        "p_pred": {k: [] for k in range(1, K + 1)},
        "p_true": {k: [] for k in range(1, K + 1)},
        "reward_pred": {k: [] for k in range(1, K + 1)},
        "reward_true": {k: [] for k in range(1, K + 1)},
        "cum_pred": {k: [] for k in range(1, K + 1)},
        "cum_true": {k: [] for k in range(1, K + 1)},
        "visual_l1": {k: [] for k in range(1, K + 1)},
        "visual_mse": {k: [] for k in range(1, K + 1)},
        "visual_persist_mse": {k: [] for k in range(1, K + 1)},
        "visual_persist_l1": {k: [] for k in range(1, K + 1)},
        "state_err": {k: [] for k in range(1, K + 1)},
        "state_err_max": {k: [] for k in range(1, K + 1)},
    }
    for i in range(0, len(starts), batch_size):
        st = starts[i:i + batch_size]
        ll = Ls[i:i + batch_size]
        B = len(st)
        s0 = torch.from_numpy(state[st]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
        p0_t = torch.from_numpy(progress[st]).to(DEV).float()
        lengths = torch.from_numpy(ll).to(DEV).long()
        raw_blocks, norm_blocks = [], []
        for k in range(1, K + 1):
            raw = torch.zeros(B, 32, 7, dtype=torch.float32)
            nm = torch.zeros(B, 32, 7, dtype=torch.float32)
            for j, (s, L) in enumerate(zip(st, ll)):
                raw[j, :L] = torch.from_numpy(np.asarray(action[s + (k - 1) * L: s + k * L])).float()
                nm[j, :L] = torch.from_numpy(np.asarray(action_norm[s + (k - 1) * L: s + k * L])).float()
            raw_blocks.append(raw.to(DEV))
            norm_blocks.append(nm.to(DEV))
        with autocast():
            p0_pred, outs = model.rollout(v0, s0, raw_blocks, norm_blocks, lengths)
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
            s_true = torch.from_numpy(state[target_idx]).to(DEV).float()
            p_true = torch.from_numpy(progress[target_idx]).to(DEV).float()
            v_pred = out["visual"].float()
            s_pred = out["state"].float()
            p_pred = out["value_next"].view(-1).float()
            rec["p_pred"][k].extend(p_pred.cpu().numpy().tolist())
            rec["p_true"][k].extend(p_true.cpu().numpy().tolist())
            rec["reward_pred"][k].extend((p_pred - p_prev_pred).cpu().numpy().tolist())
            rec["reward_true"][k].extend((p_true - p_prev_true).cpu().numpy().tolist())
            rec["cum_pred"][k].extend((p_pred - torch.from_numpy(p0_pred).to(DEV)).cpu().numpy().tolist())
            rec["cum_true"][k].extend((p_true - p0_t).cpu().numpy().tolist())
            rec["visual_l1"][k].extend((v_pred - v_target).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["visual_mse"][k].extend(((v_pred - v_target) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["visual_persist_mse"][k].extend(((v_prev_true - v_target) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist())
            rec["visual_persist_l1"][k].extend((v_prev_true - v_target).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
            se = (s_pred - s_true).abs()
            rec["state_err"][k].extend(se.mean(1).cpu().numpy().tolist())
            rec["state_err_max"][k].extend(se.max(1).values.cpu().numpy().tolist())
            p_prev_pred = p_pred
            p_prev_true = p_true
    return rec


def summarize_k(rec, K):
    out = {"n_windows": len(rec["p0_pred"])}
    out["current"] = E1.reg_metrics(rec["p0_pred"], rec["p0_true"])
    fut_pred = np.concatenate([np.asarray(rec["p_pred"][k]) for k in range(1, K + 1)])
    fut_true = np.concatenate([np.asarray(rec["p_true"][k]) for k in range(1, K + 1)])
    out["future"] = E1.reg_metrics(fut_pred, fut_true)
    rp = np.concatenate([np.asarray(rec["reward_pred"][k]) for k in range(1, K + 1)])
    rt = np.concatenate([np.asarray(rec["reward_true"][k]) for k in range(1, K + 1)])
    cp = np.concatenate([np.asarray(rec["cum_pred"][k]) for k in range(1, K + 1)])
    ct = np.concatenate([np.asarray(rec["cum_true"][k]) for k in range(1, K + 1)])
    out["reward"] = E1.reg_metrics(rp, rt)
    out["cum"] = E1.reg_metrics(cp, ct)
    out["visual"] = {
        k: {
            "l1": float(np.mean(rec["visual_l1"][k])),
            "mse": float(np.mean(rec["visual_mse"][k])),
            "persist_mse": float(np.mean(rec["visual_persist_mse"][k])),
            "persist_l1": float(np.mean(rec["visual_persist_l1"][k])),
        }
        for k in range(1, K + 1)
    }
    out["state"] = {
        k: {
            "closure_mean": float(np.mean(rec["state_err"][k])),
            "closure_max": float(np.max(rec["state_err_max"][k])),
        }
        for k in range(1, K + 1)
    }
    out["state_aggregate"] = {
        "closure_mean": float(np.mean([out["state"][k]["closure_mean"] for k in range(1, K + 1)])),
        "closure_max": float(np.max([out["state"][k]["closure_max"] for k in range(1, K + 1)])),
    }
    mse = np.concatenate([np.asarray(rec["visual_mse"][k]) for k in range(1, K + 1)])
    pmse = np.concatenate([np.asarray(rec["visual_persist_mse"][k]) for k in range(1, K + 1)])
    out["visual_aggregate"] = {
        "l1": float(np.mean(np.concatenate([np.asarray(rec["visual_l1"][k]) for k in range(1, K + 1)]))),
        "mse": float(mse.mean()),
        "persist_mse": float(pmse.mean()),
        "persist_l1": float(np.mean(np.concatenate([np.asarray(rec["visual_persist_l1"][k]) for k in range(1, K + 1)]))),
        "delta_r2_vs_persistence": float(1.0 - mse.mean() / pmse.mean()),
    }
    out["steps"] = {
        k: {
            "progress": E1.reg_metrics(rec["p_pred"][k], rec["p_true"][k]),
            "reward": E1.reg_metrics(rec["reward_pred"][k], rec["reward_true"][k]),
            "cum": E1.reg_metrics(rec["cum_pred"][k], rec["cum_true"][k]),
            "visual": out["visual"][k],
            "state": out["state"][k],
        }
        for k in range(1, K + 1)
    }
    return out


@torch.no_grad()
def episode_curves(model, episodes, offsets, lengths, action, action_norm, state, progress, feats,
                   L=24, K=3, autocast=None):
    starts = np.asarray([offsets[e] for e in episodes], np.int64)
    Ls = np.full(len(episodes), L, np.int64)
    B = len(starts)
    s0 = torch.from_numpy(state[starts]).to(DEV).float()
    v0 = torch.from_numpy(np.asarray(feats[starts])).to(DEV).float()
    lengths_t = torch.from_numpy(Ls).to(DEV).long()
    raw_blocks, norm_blocks = [], []
    for k in range(1, K + 1):
        raw = torch.zeros(B, 32, 7, dtype=torch.float32)
        nm = torch.zeros(B, 32, 7, dtype=torch.float32)
        for j, st in enumerate(starts):
            raw[j, :L] = torch.from_numpy(np.asarray(action[st + (k - 1) * L: st + k * L])).float()
            nm[j, :L] = torch.from_numpy(np.asarray(action_norm[st + (k - 1) * L: st + k * L])).float()
        raw_blocks.append(raw.to(DEV))
        norm_blocks.append(nm.to(DEV))
    with autocast():
        p0, outs = model.rollout(v0, s0, raw_blocks, norm_blocks, lengths_t)
    pred = [p0.view(-1).float().cpu().numpy()]
    for out in outs:
        pred.append(out["value_next"].view(-1).float().cpu().numpy())
    pred = np.stack(pred, 1)
    res = {}
    for i, e in enumerate(episodes):
        o = offsets[e]
        n = lengths[e]
        frames = [int(k * L) for k in range(K + 1)]
        res[str(e)] = {
            "offset": int(o), "length": int(n), "L": int(L), "K": int(K),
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
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--episode-l", type=int, default=24)
    ap.add_argument("--episode-k", type=int, default=3)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        lengths[e] = int(len(ids)); offsets[e] = int(ids[0])
    valid_next = np.zeros(len(ep), dtype=bool); valid_next[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid_next
    action_mean = action[tr].mean(0).astype(np.float32)
    action_std = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    action_norm = (action - action_mean) / action_std
    sets = {K: E1.windows_by_k_l(VAL_EPS, lengths, offsets, K) for K in range(1, K_MAX + 1)}
    rng = np.random.default_rng(1234)
    use_per_l = 10**9 if args.all else args.per_l
    vals = {}
    for K in range(1, K_MAX + 1):
        s, l = E1.sample_val_set(sets[K], use_per_l, rng)
        vals[K] = (s, l)
        print(f"K={K} windows", len(s), flush=True)

    model = load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    t0 = time.time()
    metrics = {
        "checkpoint": args.checkpoint, "per_l": "all" if args.all else args.per_l,
        "batch": args.batch, "val_eps": VAL_EPS, "train_eps": TRAIN_EPS,
        "action_mean": action_mean.tolist(), "action_std": action_std.tolist(),
        "K": {},
    }
    val_idx = np.where(np.isin(ep, VAL_EPS))[0]
    for K in range(1, K_MAX + 1):
        s, l = vals[K]
        print(f"eval K={K} windows={len(s)}", flush=True)
        rec = eval_k(model, K, s, l, action, action_norm, state, progress, feats, args.batch, autocast)
        metrics["K"][str(K)] = summarize_k(rec, K)
        print(f"K={K} done sec={time.time()-t0:.0f}", flush=True)
    metrics["K0"] = {"dense_current": dense_current(model, state, progress, feats, val_idx, args.batch, autocast)}
    metrics["K0"]["n_frames"] = int(len(val_idx))
    metrics["episode_curves"] = episode_curves(
        model, VAL_EPS, offsets, lengths, action, action_norm, state, progress, feats,
        L=args.episode_l, K=args.episode_k, autocast=autocast,
    )
    metrics["elapsed_sec"] = time.time() - t0
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    print("K0", metrics["K0"], flush=True)
    print("wrote", args.out, "sec", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
