#!/usr/bin/env python3
"""Build per-step 20 Hz DROID state-delta actions for task 9.

a_t = state_delta(s_t, s_{t+1}) for valid transitions inside an episode.
By construction s_t + a_t = s_{t+1}; this is the action convention used by
the official V-JEPA 2-AC action encoder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.models.ac_value_predictor import apply_state_delta, state_delta  # noqa: E402

D = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))


def main():
    ep = np.load(D / "episode.npy").astype(np.int64)
    s = np.load(D / "state7.npy").astype(np.float32)
    n = len(s)
    a = np.zeros((n, 7), dtype=np.float32)
    mask = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if ep[i + 1] == ep[i]:
            mask[i] = True
    idx = np.where(mask)[0]
    a[idx] = state_delta(torch.from_numpy(s[idx]), torch.from_numpy(s[idx + 1])).numpy()
    # exact closure check
    s_p = apply_state_delta(torch.from_numpy(s[idx]), torch.from_numpy(a[idx])).numpy()
    max_err = float(np.abs(s_p - s[idx + 1]).max())
    np.save(D / "action_delta.npy", a)
    tr = np.isin(ep, TRAIN_EPS) & mask
    va = np.isin(ep, VAL_EPS) & mask
    summary = {
        "n_frames": int(n),
        "n_valid_transitions": int(mask.sum()),
        "action_convention": "per-20Hz-step state delta, DROID/2-AC: xyz diff + rotation-matrix delta Euler + gripper delta",
        "max_state_closure_error": max_err,
        "train_mean": a[tr].mean(0).tolist(),
        "train_std": a[tr].std(0).tolist(),
        "val_mean": a[va].mean(0).tolist(),
        "val_std": a[va].std(0).tolist(),
    }
    (D / "action_delta_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("n_frames", "n_valid_transitions", "max_state_closure_error")}, indent=2))
    print("action mean", np.round(summary["train_mean"], 5))
    print("action std", np.round(summary["train_std"], 5))


if __name__ == "__main__":
    main()
