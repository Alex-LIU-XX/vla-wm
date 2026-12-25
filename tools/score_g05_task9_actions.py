#!/usr/bin/env python3
"""Score G0.5 action chunks on task9 with task9 v3.1 world models."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
from prepare_task9_v31_data import state7_from_state8, action_delta_arrays  # noqa: E402

DEV = "cuda"
BASE = ROOT / "results/g05_task9_action_scoring"
META = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31/meta.json")
MODELS = {
    "A": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_algo_seed0_best.pt",
    "C2_last": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_dev_seed0_last.pt",
    "C2_bestbranch": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_dev_seed0_best_branch.pt",
    "C4_last": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_channel_seed0_last.pt",
    "C6_last": "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31/task9_vjepa_value_v31_cf_centered_dev_seed0_last.pt",
}


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV31(base).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def top1(true, pred):
    return float(np.argmax(pred) == np.argmax(true))


def pairwise(true, pred):
    ok = 0; n = 0
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            if abs(true[i] - true[j]) < 1e-4:
                continue
            n += 1
            if (true[i] > true[j]) == (pred[i] > pred[j]):
                ok += 1
            elif abs(pred[i] - pred[j]) < 1e-6:
                ok += 0.5
    return ok, n


def main():
    meta = json.loads(META.read_text())
    mean = np.asarray(meta["action_mean"], np.float32)
    std = np.asarray(meta["action_std"], np.float32)
    states8 = np.load(BASE / "branches/branch_states8.npy")
    qpos = np.load(BASE / "branches/branch_qpos.npy").astype(np.float32)
    feats = np.load(BASE / "branches/features_ext_2ac.npy").reshape(len(states8), 3, 11, 256, 1408)
    bmeta = json.loads((BASE / "branches/meta.json").read_text())

    state7 = state7_from_state8(states8)
    dell = np.zeros((len(state7), 3, 10, 7), np.float32)
    for p in range(len(state7)):
        dell[p] = action_delta_arrays(state7[p])  # [3,10,7]
    dell_norm = (dell - mean[None, None, None, :]) / std[None, None, None, :]
    S = torch.from_numpy(state7).to(DEV).float()
    Araw = torch.from_numpy(dell).to(DEV).float()
    Anorm = torch.from_numpy(dell_norm).to(DEV).float()
    F0 = torch.from_numpy(np.asarray(feats[:, :, 0])).to(DEV).float()
    lengths = torch.tensor([10], device=DEV, dtype=torch.long)
    # Same current start for the three branches; encode once per branch for simplicity.
    q0 = qpos[:, :, 0].mean(1)
    q1 = qpos[:, :, -1]
    qdelta = qpos[:, :, -1] - qpos[:, :, 0]
    out = {"meta": {"n_points": int(len(state7)), "n_branches": int(len(state7) * 3)}, "models": {}}
    for name, ckpt in MODELS.items():
        print("scoring", name, flush=True)
        model = load_model(ckpt)
        p0_all, p1_all = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for p in range(len(state7)):
                v = F0[p]  # 3,256,1408
                s = S[p, :, 0]  # 3,7
                raw = Araw[p]  # 3,10,7
                nm = Anorm[p]
                # rollout expects list of one action block, not a batch of branches: loop branches
                pp0, pp1 = [], []
                for b in range(3):
                    z = model.encode(v[b:b + 1], s[b:b + 1])
                    _, outs = model.rollout(z, [raw[b:b + 1]], [nm[b:b + 1]], lengths)
                    pp0.append(float(model.process(z).view(-1)[0]))
                    pp1.append(float(outs[0]["value_next"].view(-1)[0]))
                p0_all.append(pp0); p1_all.append(pp1)
        p0 = np.asarray(p0_all); p1 = np.asarray(p1_all)
        # metrics over points
        t1 = [top1(q1[p], p1[p]) for p in range(len(p1))]
        pw_ok = pw_n = 0
        for p in range(len(p1)):
            a, b = pairwise(q1[p], p1[p])
            pw_ok += a; pw_n += b
        t1_correct = [float(np.argmax(p1[p]) == 0) for p in range(len(p1))]
        # flatten rank / delta
        rho_abs = float(spearmanr(p1.reshape(-1), q1.reshape(-1)).correlation)
        rho_delta = float(spearmanr((p1 - p0).reshape(-1), qdelta.reshape(-1)).correlation)
        out["models"][name] = {
            "checkpoint": ckpt,
            "p0": p0.tolist(), "p1": p1.tolist(),
            "q0": q0.tolist(), "q1": q1.tolist(),
            "top1_true_best": float(np.mean(t1)),
            "top1_correct_action": float(np.mean(t1_correct)),
            "pairwise": float(pw_ok / max(1, pw_n)),
            "pairwise_correct_n": int(pw_n),
            "spearman_abs": rho_abs,
            "spearman_delta": rho_delta,
            "p1_mean": float(p1.mean()), "q1_mean": float(q1.mean()),
        }
        print(name, json.dumps(out["models"][name], indent=2)[:1200], flush=True)
        del model
        torch.cuda.empty_cache()
    (BASE / "scoring_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("p0", "p1", "q0", "q1")}
                      for k, v in out["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
