#!/usr/bin/env python3
"""G0.5-specific raw-action adapter with leave-one-episode-out training."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code")); sys.path.insert(0, str(ROOT / "tools"))
from prepare_task9_v31_data import state7_from_state8, action_delta_arrays  # noqa: E402
from train_g05_action_adapter import Adapter  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BASE = ROOT / "results/g05_task9_action_scoring"
META = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta.json")
TIDS = [577, 578, 580]
L = 10


def chunks_for(tid):
    d = np.load(BASE / f"rollouts/{tid}/rollout.npz")
    s7 = state7_from_state8(d["state8"])
    raw = d["actions"]
    Xa, Xs, Y = [], [], []
    for t in range(len(s7) - L):
        Xa.append(raw[t:t + L]); Xs.append(s7[t]); Y.append(action_delta_arrays(s7[t:t + L + 1]))
    return np.asarray(Xa, np.float32), np.asarray(Xs, np.float32), np.asarray(Y, np.float32)


def r2(true, pred):
    true = true.reshape(-1, 7); pred = pred.reshape(-1, 7)
    ss_res = ((true - pred) ** 2).sum(0)
    ss_tot = ((true - true.mean(0, keepdims=True)) ** 2).sum(0)
    return (1 - ss_res / np.maximum(ss_tot, 1e-12)).astype(np.float32)


def main():
    torch.manual_seed(0); np.random.seed(0)
    meta = json.loads(META.read_text())
    dmean = np.asarray(meta["action_mean"], np.float32); dstd = np.asarray(meta["action_std"], np.float32)
    data = {tid: chunks_for(tid) for tid in TIDS}
    out = {}
    for held in TIDS:
        train_tids = [t for t in TIDS if t != held]
        Xa = np.concatenate([data[t][0] for t in train_tids])
        Xs = np.concatenate([data[t][1] for t in train_tids])
        Y = np.concatenate([data[t][2] for t in train_tids])
        n = len(Xa); idx = np.arange(n); np.random.shuffle(idx)
        val_idx = idx[:max(20, n // 8)]; tr_idx = idx[max(20, n // 8):]
        a_mean = Xa[tr_idx].mean((0, 1)); a_std = np.maximum(Xa[tr_idx].std((0, 1)), 1e-6)
        s_mean = Xs[tr_idx].mean(0); s_std = np.maximum(Xs[tr_idx].std(0), 1e-6)
        An = (Xa - a_mean) / a_std; Sn = (Xs - s_mean) / s_std; Yn = (Y - dmean) / dstd
        def T(x): return torch.from_numpy(np.asarray(x, np.float32)).to(DEV)
        model = Adapter(hidden=128).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
        best = (1e9, None)
        for epoch in range(200):
            model.train(); perm = np.random.permutation(tr_idx)
            for i in range(0, len(perm), 64):
                j = perm[i:i + 64]
                pred = model(T(An[j]), T(Sn[j])); loss = F.l1_loss(pred, T(Yn[j]))
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                pred = model(T(An[val_idx]), T(Sn[val_idx])).cpu().numpy()
                l1 = float(np.abs(pred - Yn[val_idx]).mean())
            if l1 < best[0]:
                best = (l1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        model.load_state_dict(best[1]); model.eval()
        # held-out rollout chunks
        xa, xs, y = data[held]
        with torch.no_grad():
            pred = model(T((xa - a_mean) / a_std), T((xs - s_mean) / s_std)).cpu().numpy() * dstd + dmean
        rr = r2(y, pred)
        print("fold", held, "train", len(tr_idx), "val", len(val_idx), "bestL1", best[0],
              "held R2 mean", float(rr.mean()), "dims", rr.round(3), flush=True)
        torch.save({"state_dict": model.state_dict(), "a_mean": a_mean.tolist(), "a_std": a_std.tolist(),
                    "s_mean": s_mean.tolist(), "s_std": s_std.tolist(), "d_mean": dmean.tolist(),
                    "d_std": dstd.tolist(), "L": L, "held_out": held}, BASE / f"action_adapter_g05_loo{held}.pt")
        out[str(held)] = {"train_chunks": int(len(tr_idx)), "val_chunks": int(len(val_idx)),
                          "val_l1": float(best[0]), "held_r2_mean": float(rr.mean()),
                          "held_r2_dims": rr.tolist()}
    (BASE / "action_adapter_g05_loo_metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
