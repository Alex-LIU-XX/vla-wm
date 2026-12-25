#!/usr/bin/env python3
"""Learn raw LIBERO OSC action chunk -> 20Hz state-delta action chunk.

Trained only on the 45 task9 demos, then tested on held-out demo chunks and
G0.5 rollout/branch chunks.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.models.ac_value_predictor import state_delta  # noqa: E402
from prepare_task9_v31_data import state7_from_state8, action_delta_arrays  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEMO = ROOT / "data/task9_demo_actions.npz"
TASK9 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
META = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta.json")
BASE = ROOT / "results/g05_task9_action_scoring"
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
L = 10


def demo_chunks():
    D = np.load(DEMO)
    ep = np.load(TASK9 / "episode.npy").astype(np.int64)
    s7 = np.load(TASK9 / "state7.npy").astype(np.float32)
    Xa, Xs, Y = [], [], []
    by_ep = {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        by_ep[e] = (ids, s7[ids])
    for e in range(383, 433):
        ids, st = by_ep[e]
        a = D[f"ep{e}_a"].copy().astype(np.float32)
        a[:, 6] = 1.0 - 2.0 * a[:, 6]
        d = action_delta_arrays(st)  # [n-1,7]
        for t in range(len(st) - L):
            Xa.append(a[t:t + L]); Xs.append(st[t]); Y.append(d[t:t + L])
    return np.asarray(Xa, np.float32), np.asarray(Xs, np.float32), np.asarray(Y, np.float32)


def g05_chunks(npz_path, branch=False):
    d = np.load(npz_path)
    s8 = d["state8"] if not branch else d["branch_states8"]
    raw = d["actions"] if not branch else d["branch_actions"]
    if not branch:
        s7 = state7_from_state8(s8)
        Xa, Xs, Y = [], [], []
        for t in range(len(s7) - L):
            Xa.append(raw[t:t + L]); Xs.append(s7[t])
            Y.append(action_delta_arrays(s7[t:t + L + 1]))
        return np.asarray(Xa, np.float32), np.asarray(Xs, np.float32), np.asarray(Y, np.float32)
    s7 = state7_from_state8(s8)
    return raw.reshape(-1, L, 7).astype(np.float32), s7[:, 0].reshape(-1, 7).astype(np.float32), action_delta_arrays(s7).reshape(-1, L, 7).astype(np.float32)


class Adapter(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7 * L + 7, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 7 * L),
        )

    def forward(self, a, s):
        return self.net(torch.cat([a.reshape(a.size(0), -1), s], 1)).view(-1, L, 7)


def r2(true, pred):
    true = true.reshape(-1, 7); pred = pred.reshape(-1, 7)
    ss_res = ((true - pred) ** 2).sum(0)
    ss_tot = ((true - true.mean(0, keepdims=True)) ** 2).sum(0)
    return (1 - ss_res / np.maximum(ss_tot, 1e-12)).astype(np.float32)


def main():
    torch.manual_seed(0); np.random.seed(0)
    meta = json.loads(META.read_text())
    dmean = np.asarray(meta["action_mean"], np.float32); dstd = np.asarray(meta["action_std"], np.float32)

    Xa, Xs, Y = demo_chunks()
    ep_owner = []
    # rebuild owner labels to split by episode
    D = np.load(DEMO); ep = np.load(TASK9 / "episode.npy").astype(np.int64)
    counts = []
    for e in range(383, 433):
        n = int((ep == e).sum())
        counts.append((e, max(0, n - L)))
    train_mask = np.zeros(len(Xa), bool); off = 0
    for e, n in counts:
        train_mask[off:off + n] = e in TRAIN_EPS
        off += n
    print("demo chunks", Xa.shape, "train", int(train_mask.sum()), "val", int((~train_mask).sum()))

    a_mean = Xa[train_mask].mean((0, 1)); a_std = np.maximum(Xa[train_mask].std((0, 1)), 1e-6)
    s_mean = Xs[train_mask].mean(0); s_std = np.maximum(Xs[train_mask].std(0), 1e-6)
    An = (Xa - a_mean) / a_std; Sn = (Xs - s_mean) / s_std; Yn = (Y - dmean) / dstd

    def tensor(x): return torch.from_numpy(np.asarray(x, np.float32)).to(DEV)
    model = Adapter().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120)
    tr_idx = np.where(train_mask)[0]; va_idx = np.where(~train_mask)[0]
    best = (1e9, None)
    for epoch in range(120):
        model.train()
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            a = tensor(An[idx]); s = tensor(Sn[idx]); y = tensor(Yn[idx])
            pred = model(a, s)
            loss = F.l1_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = model(tensor(An[va_idx]), tensor(Sn[va_idx])).cpu().numpy()
            y = Yn[va_idx]
            l1 = float(np.abs(pred - y).mean())
        if l1 < best[0]:
            best = (l1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if epoch % 20 == 0:
            print(f"epoch {epoch} val L1 {l1:.4f}", flush=True)
    model.load_state_dict(best[1])
    torch.save({"state_dict": model.state_dict(), "a_mean": a_mean.tolist(), "a_std": a_std.tolist(),
                "s_mean": s_mean.tolist(), "s_std": s_std.tolist(), "d_mean": dmean.tolist(),
                "d_std": dstd.tolist(), "L": L}, BASE / "action_adapter_demo.pt")
    print("best val L1", best[0])

    def evaluate(name, Xa, Xs, Y):
        Xa = (Xa - a_mean) / a_std; Xs = (Xs - s_mean) / s_std
        with torch.no_grad():
            pred = model(tensor(Xa), tensor(Xs)).cpu().numpy() * dstd + dmean
        r = r2(Y, pred)
        out = {"n": int(len(Xa)), "r2_dims": r.tolist(), "r2_mean": float(r.mean()),
               "mae": float(np.abs(pred - Y).mean()), "mae_per_dim": np.abs(pred - Y).mean((0, 1)).tolist()}
        print(name, json.dumps(out, indent=2))
        return out

    val = evaluate("demo_val", Xa[va_idx], Xs[va_idx], Y[va_idx])
    # cross-domain: G0.5 rollouts
    roll = []
    for tid in [577, 578, 580]:
        xa, xs, y = g05_chunks(BASE / f"rollouts/{tid}/rollout.npz")
        roll.append((xa, xs, y))
    g05 = evaluate("g05_rollout", np.concatenate([r[0] for r in roll]), np.concatenate([r[1] for r in roll]), np.concatenate([r[2] for r in roll]))
    xa, xs, y = g05_chunks(BASE / "branches/branch_states8.npy", branch=True) if False else (None, None, None)
    # branch data separately
    b = np.load(BASE / "branches/branch_states8.npy")
    br_raw = np.load(BASE / "branches/branch_actions.npy").reshape(-1, L, 7).astype(np.float32)
    s7b = state7_from_state8(b)
    br_s7 = s7b[:, :, 0].reshape(-1, 7).astype(np.float32)
    br_d = action_delta_arrays(s7b).reshape(-1, L, 7).astype(np.float32)
    branch = evaluate("g05_branches", br_raw, br_s7, br_d)
    (BASE / "action_adapter_metrics.json").write_text(json.dumps({"demo_val": val, "g05_rollout": g05, "g05_branches": branch}, indent=2))


if __name__ == "__main__":
    main()
