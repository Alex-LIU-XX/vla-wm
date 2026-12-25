#!/usr/bin/env python3
"""Diagnostic per-step raw action + current state -> state-delta adapter."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code")); sys.path.insert(0, str(ROOT / "tools"))
from prepare_task9_v31_data import state7_from_state8, action_delta_arrays  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEMO = ROOT / "data/task9_demo_actions.npz"
TASK9 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
META = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta.json")
BASE = ROOT / "results/g05_task9_action_scoring"
TRAIN_EPS = list(range(383, 428)); VAL_EPS = list(range(428, 433))


class StepAdapter(nn.Module):
    def __init__(self, h=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(21, h), nn.LayerNorm(h), nn.SiLU(),
                                 nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, 7))
    def forward(self, x): return self.net(x)


def demo_transitions():
    D = np.load(DEMO); ep = np.load(TASK9 / "episode.npy").astype(np.int64); s7 = np.load(TASK9 / "state7.npy").astype(np.float32)
    X, Y, E = [], [], []
    for e in range(383, 433):
        ids = np.where(ep == e)[0]; st = s7[ids]
        a = D[f"ep{e}_a"].copy().astype(np.float32); a[:, 6] = 1 - 2 * a[:, 6]
        d = action_delta_arrays(st)
        for t in range(len(st) - 1):
            prev = a[t - 1] if t > 0 else np.zeros(7, np.float32)
            X.append(np.concatenate([a[t], st[t], prev])); Y.append(d[t]); E.append(e)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(E)


def g05_rollout(tid):
    d = np.load(BASE / f"rollouts/{tid}/rollout.npz")
    a = d["actions"].astype(np.float32); s7 = state7_from_state8(d["state8"])
    X, Y = [], []
    for t in range(len(a)):
        prev = a[t - 1] if t > 0 else np.zeros(7, np.float32)
        X.append(np.concatenate([a[t], s7[t], prev])); Y.append(action_delta_arrays(s7[t:t + 2])[0])
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


def g05_branch():
    s8 = np.load(BASE / "branches/branch_states8.npy"); s7 = state7_from_state8(s8)
    a = np.load(BASE / "branches/branch_actions.npy").astype(np.float32)
    d = action_delta_arrays(s7)
    X, Y = [], []
    for pi in range(a.shape[0]):
        for b in range(3):
            for t in range(10):
                prev = a[pi, b, t - 1] if t > 0 else np.zeros(7, np.float32)
                X.append(np.concatenate([a[pi, b, t], s7[pi, b, t], prev])); Y.append(d[pi, b, t])
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


def r2(y, p):
    ssr = ((y - p) ** 2).sum(0); sst = ((y - y.mean(0, keepdims=True)) ** 2).sum(0)
    return (1 - ssr / np.maximum(sst, 1e-12)).astype(np.float32)


def main():
    torch.manual_seed(0); np.random.seed(0)
    meta = json.loads(META.read_text()); dmean = np.asarray(meta["action_mean"], np.float32); dstd = np.asarray(meta["action_std"], np.float32)
    X, Y, E = demo_transitions()
    tr = np.isin(E, TRAIN_EPS); va = np.isin(E, VAL_EPS)
    mu = X[tr].mean(0); sd = np.maximum(X[tr].std(0), 1e-6)
    Xn = (X - mu) / sd; Yn = (Y - dmean) / dstd
    def T(a): return torch.from_numpy(np.asarray(a, np.float32)).to(DEV)
    m = StepAdapter().to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    best = (1e9, None)
    for epoch in range(120):
        m.train(); perm = np.random.permutation(np.where(tr)[0])
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            loss = F.l1_loss(m(T(Xn[j])), T(Yn[j])); opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); m.eval()
        with torch.no_grad():
            l1 = float(np.abs(m(T(Xn[va])).cpu().numpy() - Yn[va]).mean())
        if l1 < best[0]: best = (l1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        if epoch % 20 == 0: print("epoch", epoch, "val L1", l1, flush=True)
    m.load_state_dict(best[1]); m.eval()
    print("best", best[0])
    torch.save({"state_dict": m.state_dict(), "x_mean": mu.tolist(), "x_std": sd.tolist(),
                "d_mean": dmean.tolist(), "d_std": dstd.tolist()}, BASE / "action_adapter_step_demo.pt")
    def ev(name, X, Y):
        with torch.no_grad():
            p = m(T((X - mu) / sd)).cpu().numpy() * dstd + dmean
        rr = r2(Y, p); print(name, "R2", rr.round(3), "mean", float(rr.mean()), "MAE", float(np.abs(Y - p).mean()))
        return {"r2_dims": rr.tolist(), "r2_mean": float(rr.mean()), "mae": float(np.abs(Y - p).mean())}
    out = {"demo_val": ev("demo_val", X[va], Y[va])}
    for tid in [577, 578, 580]:
        X2, Y2 = g05_rollout(tid); out[f"rollout_{tid}"] = ev(f"rollout_{tid}", X2, Y2)
    X2, Y2 = g05_branch(); out["g05_branches"] = ev("g05_branches", X2, Y2)
    (BASE / "action_adapter_step_metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
