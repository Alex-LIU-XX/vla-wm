#!/usr/bin/env python3
"""Optional K=1 action-conditioning control for the task-9 value model.

Compare the same start states/latents with (a) their true action block,
(b) an action block from a random other window of the same length, and
(c) the training-set mean action (zero after z-score normalization).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_task9_vjepa_value as E  # noqa: E402

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))


@torch.no_grad()
def run_one(model, action_blocks, starts, L, s0, v0, p0, targets, autocast, batch=24):
    """Return per-window visual/state/value/reward metrics for one action condition."""
    # action_blocks: [N, L, 7]; starts: [N]; targets: dict of tensors on CPU
    n = len(starts)
    out = {k: [] for k in ("visual_l1", "visual_mse", "delta_mae", "p1_mae", "reward_mae")}
    for i in range(0, n, batch):
        j = min(i + batch, n)
        B = j - i
        aa = torch.zeros(B, 32, 7, device=DEV)
        # blocks are already padded only to L; copy into the canonical 32-slot encoder input
        aa[:, :L] = torch.from_numpy(action_blocks[i:j]).to(DEV).float()
        lengths = torch.full((B,), L, device=DEV, dtype=torch.long)
        with autocast():
            p0p, outs = model.rollout(v0[i:j].to(DEV), s0[i:j].to(DEV), [aa], lengths)
        o = outs[0]
        p1 = o["value_next"].view(-1).float()
        vt = F.layer_norm(torch.from_numpy(np.asarray(targets["v1"][i:j])).to(DEV).float(), (1408,))
        st = torch.from_numpy(targets["s1"][i:j]).to(DEV).float()
        pt = torch.from_numpy(targets["p1"][i:j]).to(DEV).float()
        p0t = torch.from_numpy(targets["p0"][i:j]).to(DEV).float()
        sd = torch.from_numpy(targets["s0"][i:j]).to(DEV).float()
        dt = E.state_delta(sd, st)
        out["visual_l1"].extend((o["visual"].float() - vt).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
        out["visual_mse"].extend(((o["visual"].float() - vt) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist())
        out["delta_mae"].extend((o["delta"].float() - dt).abs().mean(dim=-1).cpu().numpy().tolist())
        out["p1_mae"].extend((p1 - pt).abs().cpu().numpy().tolist())
        out["reward_mae"].extend(((p1 - p0p.view(-1).float()) - (pt - p0t)).abs().cpu().numpy().tolist())
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-l", type=int, default=16)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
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
    sets = E.windows_by_k_l(VAL_EPS, lengths, offsets, 1)
    rng = np.random.default_rng(args.seed)

    model = E.load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    records = {"true": [], "shuffled": [], "mean_action": []}
    diffs = []
    for L in range(E.MIN_L, E.MAX_L + 1):
        arr = sets[L]
        if len(arr) == 0:
            continue
        n = min(args.per_l, len(arr))
        starts = arr[rng.choice(len(arr), size=n, replace=False)]
        # random other windows from the same L, with replacement
        shuf_starts = arr[rng.integers(0, len(arr), size=n)]
        a_true = np.stack([action_n[s:s + L] for s in starts])
        a_shuf = np.stack([action_n[s:s + L] for s in shuf_starts])
        a_mean = np.zeros_like(a_true)
        s0 = torch.from_numpy(state[starts]).float()
        v0 = torch.from_numpy(np.asarray(feats[starts])).float()
        p0 = progress[starts]
        target = {
            "v1": np.asarray(feats[starts + L]).copy(),
            "s1": state[starts + L].copy(),
            "p1": progress[starts + L].copy(),
            "p0": p0.copy(),
            "s0": state[starts].copy(),
        }
        for name, blocks in (("true", a_true), ("shuffled", a_shuf), ("mean_action", a_mean)):
            r = run_one(model, blocks, starts, L, s0, v0, p0, target, autocast, args.batch)
            r["L"] = int(L)
            records[name].append(r)
        # action sensitivity: predicted p1 and visual distance true vs shuffled
        # recompute two small batches is handled inside a helper below
        # (kept simple: evaluate absolute difference with same rollout code)
        # Use run_one-like forward:
        with torch.no_grad():
            # same starts, one batch at a time
            for i in range(0, len(starts), args.batch):
                j = min(i + args.batch, len(starts)); B = j - i
                a1 = torch.zeros(B, 32, 7, device=DEV); a2 = torch.zeros(B, 32, 7, device=DEV)
                a1[:, :L] = torch.from_numpy(a_true[i:j]).to(DEV).float()
                a2[:, :L] = torch.from_numpy(a_shuf[i:j]).to(DEV).float()
                l = torch.full((B,), L, device=DEV, dtype=torch.long)
                with autocast():
                    _, o1 = model.rollout(v0[i:j].to(DEV), s0[i:j].to(DEV), [a1], l)
                    _, o2 = model.rollout(v0[i:j].to(DEV), s0[i:j].to(DEV), [a2], l)
                diffs.append({
                    "p1_abs": float((o1[0]["value_next"].view(-1) - o2[0]["value_next"].view(-1)).abs().mean()),
                    "visual_l1": float((o1[0]["visual"] - o2[0]["visual"]).abs().mean()),
                    "delta_l1": float((o1[0]["delta"] - o2[0]["delta"]).abs().mean()),
                })

    def mean_records(rs, keys):
        return {k: float(np.mean([r[k] for r in rs])) for k in keys}

    keys = ("visual_l1", "visual_mse", "delta_mae", "p1_mae", "reward_mae")
    summary = {
        "checkpoint": args.checkpoint,
        "per_l": args.per_l,
        "n_windows": int(sum(r["L"] for r in records["true"])),  # not used for count
        "true": mean_records(records["true"], keys),
        "shuffled": mean_records(records["shuffled"], keys),
        "mean_action": mean_records(records["mean_action"], keys),
        "true_vs_shuffled_difference": {
            k: float(np.mean([d[k] for d in diffs])) for k in ("p1_abs", "visual_l1", "delta_l1")
        },
    }
    summary["n_windows"] = int(sum(args.per_l if len(sets[L]) > args.per_l else len(sets[L])
                                    for L in range(E.MIN_L, E.MAX_L + 1)))
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
