#!/usr/bin/env python3
"""K=1 action-conditioning control for v2 (deterministic state)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_task9_vjepa_value as E1  # noqa: E402
import evaluate_task9_vjepa_value_v2 as E2  # noqa: E402

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))


@torch.no_grad()
def eval_condition(model, starts, L, raw_blocks, norm_blocks, state, progress, feats, autocast, batch=32):
    n = len(starts)
    m = {k: [] for k in ("visual_l1", "p1_mae", "reward_mae", "state_err")}
    for i in range(0, n, batch):
        j = min(i + batch, n); B = j - i
        s0 = torch.from_numpy(state[starts[i:j]]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats[starts[i:j]])).to(DEV).float()
        p0t = torch.from_numpy(progress[starts[i:j]]).to(DEV).float()
        p1t = torch.from_numpy(progress[starts[i:j] + L]).to(DEV).float()
        st1 = torch.from_numpy(state[starts[i:j] + L]).to(DEV).float()
        vt = F.layer_norm(torch.from_numpy(np.asarray(feats[starts[i:j] + L])).to(DEV).float(), (1408,))
        lengths = torch.full((B,), L, device=DEV, dtype=torch.long)
        raw = torch.zeros(B, 32, 7, device=DEV)
        nm = torch.zeros(B, 32, 7, device=DEV)
        raw[:, :L] = torch.from_numpy(raw_blocks[i:j]).to(DEV)
        nm[:, :L] = torch.from_numpy(norm_blocks[i:j]).to(DEV)
        with autocast():
            p0, outs = model.rollout(v0, s0, [raw], [nm], lengths)
        p1 = outs[0]["value_next"].view(-1).float()
        m["visual_l1"].extend((outs[0]["visual"].float() - vt).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
        m["p1_mae"].extend((p1 - p1t).abs().cpu().numpy().tolist())
        m["reward_mae"].extend(((p1 - p0.view(-1)) - (p1t - p0t)).abs().cpu().numpy().tolist())
        m["state_err"].extend((outs[0]["state"].float() - st1).abs().mean(1).cpu().numpy().tolist())
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-l", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        lengths[e] = len(ids); offsets[e] = int(ids[0])
    valid_next = np.zeros(len(ep), dtype=bool); valid_next[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid_next
    mean = action[tr].mean(0).astype(np.float32)
    std = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    an = (action - mean) / std
    sets = E1.windows_by_k_l(VAL_EPS, lengths, offsets, 1)
    rng = np.random.default_rng(args.seed)
    model = E2.load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    rec = {"true": [], "shuffled": [], "mean_action": []}
    diffs = []
    for L in range(10, 33):
        arr = sets[L]
        if len(arr) == 0:
            continue
        n = min(args.per_l, len(arr))
        starts = arr[rng.choice(len(arr), size=n, replace=False)]
        shuf = arr[rng.integers(0, len(arr), size=n)]
        a_true = np.stack([action[s:s + L] for s in starts])
        an_true = np.stack([an[s:s + L] for s in starts])
        a_shuf = np.stack([action[s:s + L] for s in shuf])
        an_shuf = np.stack([an[s:s + L] for s in shuf])
        a_mean = np.zeros_like(a_true)
        an_mean = np.zeros_like(an_true)
        for name, raw, norm in (("true", a_true, an_true), ("shuffled", a_shuf, an_shuf),
                                ("mean_action", a_mean, an_mean)):
            r = eval_condition(model, starts, L, raw, norm, state, progress, feats, autocast)
            r["L"] = int(L)
            rec[name].append(r)
        # predicted p1 distance, true vs shuffled
        rows = []
        for i in range(0, len(starts), 32):
            j = min(i + 32, len(starts)); B = j - i
            s0 = torch.from_numpy(state[starts[i:j]]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(feats[starts[i:j]])).to(DEV).float()
            lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
            raw = torch.zeros(B, 32, 7, device=DEV); nm = torch.zeros(B, 32, 7, device=DEV)
            raw[:, :L] = torch.from_numpy(a_true[i:j]).to(DEV)
            nm[:, :L] = torch.from_numpy(an_true[i:j]).to(DEV)
            raw2 = torch.zeros(B, 32, 7, device=DEV); nm2 = torch.zeros(B, 32, 7, device=DEV)
            raw2[:, :L] = torch.from_numpy(a_shuf[i:j]).to(DEV)
            nm2[:, :L] = torch.from_numpy(an_shuf[i:j]).to(DEV)
            with autocast():
                _, o1 = model.rollout(v0, s0, [raw], [nm], lengths_t)
                _, o2 = model.rollout(v0, s0, [raw2], [nm2], lengths_t)
            rows.append({"p1_abs": float((o1[0]["value_next"] - o2[0]["value_next"]).abs().mean()),
                         "visual_l1": float((o1[0]["visual"] - o2[0]["visual"]).abs().mean()),
                         "state_err": float((o1[0]["state"] - o2[0]["state"]).abs().mean())})
        diffs.append(rows)
    keys = ("visual_l1", "p1_mae", "reward_mae", "state_err")
    summary = {
        "checkpoint": args.checkpoint, "per_l": args.per_l,
        "n_windows": int(sum(r["L"] for r in rec["true"])),
        "true": {k: float(np.mean([r[k] for r in rec["true"]])) for k in keys},
        "shuffled": {k: float(np.mean([r[k] for r in rec["shuffled"]])) for k in keys},
        "mean_action": {k: float(np.mean([r[k] for r in rec["mean_action"]])) for k in keys},
        "true_vs_shuffled_difference": {k: float(np.mean([x[k] for row in diffs for x in row]))
                                        for k in ("p1_abs", "visual_l1", "state_err")},
    }
    summary["n_windows"] = int(sum(min(args.per_l, len(sets[L])) for L in range(10, 33) if len(sets[L]) > 0))
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
