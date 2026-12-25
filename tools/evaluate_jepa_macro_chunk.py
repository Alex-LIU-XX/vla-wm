"""Evaluate direct action-chunk predictors vs one-step AR rollout.

For each H:
  direct: predictor_h(z_t, net_action_{t:t+H}, s_t) -> z_{t+H}
  ar:     predictor_1 rolled out H times with per-step actions
Both are evaluated on the same val/test windows and the same 8-way
true-vs-negative action-ranking protocol.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
MODELS = Path("/mnt/data/wm_robust_vla_weights/jepa_ac_chunk_study")
OUT = DATA / "chunk_study"
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"


def euler_to_matrix(a):
    cx, cy, cz = np.cos(a[..., 0]), np.cos(a[..., 1]), np.cos(a[..., 2])
    sx, sy, sz = np.sin(a[..., 0]), np.sin(a[..., 1]), np.sin(a[..., 2])
    return np.stack([
        np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        np.stack([-sy, cy * sx, cy * cx], -1),
    ], -2)


def matrix_to_euler(R):
    return np.stack([
        np.arctan2(R[..., 2, 1], R[..., 2, 2]),
        np.arctan2(-R[..., 2, 0], np.sqrt(R[..., 2, 1] ** 2 + R[..., 2, 2] ** 2)),
        np.arctan2(R[..., 1, 0], R[..., 0, 0]),
    ], -1)


def macro_action(s0, s1):
    R0 = euler_to_matrix(s0[..., 3:6])
    R1 = euler_to_matrix(s1[..., 3:6])
    return np.concatenate([
        s1[..., :3] - s0[..., :3],
        matrix_to_euler(R1 @ np.swapaxes(R0, -1, -2)),
        s1[..., 6:7] - s0[..., 6:7],
    ], -1).astype(np.float32)


def new_pose(pose, action):
    R0 = euler_to_matrix(pose[:, 3:6])
    R1 = euler_to_matrix(action[:, 3:6])
    ang = matrix_to_euler(R1 @ R0)
    return np.concatenate([
        pose[:, :3] + action[:, :3],
        ang,
        np.clip(pose[:, 6:7] + action[:, 6:7], 0, 1),
    ], 1).astype(np.float32)


def load_model(path):
    _, predictor = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "predictor" in state:
        state = state["predictor"]
    predictor.load_state_dict(_clean_backbone_key(state), strict=True)
    predictor = predictor.cuda().to(torch.bfloat16).eval()
    return predictor


@torch.no_grad()
def rollout_h1(predictor, z0, s0, actions):
    B, H, _ = actions.shape
    z_hist = F.layer_norm(z0.float(), (z0.size(-1),)).reshape(B, 256, -1)
    state = s0.clone()
    a_hist, s_hist = [], []
    for h in range(H):
        a_hist.append(actions[:, h].unsqueeze(1))
        s_hist.append(state.unsqueeze(1))
        p = predictor(
            z_hist.to(torch.bfloat16),
            torch.cat(a_hist, 1).to(torch.bfloat16),
            torch.cat(s_hist, 1).to(torch.bfloat16),
        )[:, -256:].float()
        p = F.layer_norm(p, (p.size(-1),))
        z_hist = torch.cat([z_hist, p.reshape(B, 256, -1)], 1)
        state = torch.from_numpy(new_pose(state.cpu().numpy(), actions[:, h].cpu().numpy())).to(state.device)
    return z_hist[:, -256:]


def build_macro(S, ep, H):
    N = len(S)
    AM = np.zeros((N, 7), dtype=np.float32)
    valid = np.zeros(N, dtype=bool)
    for j in range(0, N, 4096):
        k = min(j + 4096, N)
        idx = np.arange(j, k)
        idx = idx[idx + H < N]
        idx = idx[ep[idx + H] == ep[idx]]
        if len(idx):
            AM[idx] = macro_action(S[idx], S[idx + H])
            valid[idx] = True
    return AM, valid


def rank_losses(losses):
    lt = torch.stack(losses, 1)
    ranks = (lt.argsort(1) == 0).nonzero()[:, 1].float().add(1)
    return float((ranks == 1).float().mean()), float(ranks.mean())


@torch.no_grad()
def eval_direct(predictor, AM, S, feats, ep, eps, H, frames, batch=16, nrand=5, seed=0):
    rng = np.random.default_rng(seed)
    all_ids = np.array([i for i in range(len(S) - H) if ep[i + H] == ep[i]])
    test_ids = np.array([i for i in range(len(S) - H) if eps[0] <= ep[i] <= eps[1] and ep[i + H] == ep[i]])
    pool = all_ids[np.isin(ep[all_ids], np.arange(0, 403))]
    mse, l1, persist, zero = [], [], [], []
    top1, rankmean = [], []
    pixel = []
    for j in range(0, len(test_ids), batch):
        ids = test_ids[j:j + batch]
        z0 = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        zt = torch.from_numpy(np.asarray(feats[ids + H])).to(DEV).float()
        z0n = F.layer_norm(z0, (z0.size(-1),))
        ztn = F.layer_norm(zt, (zt.size(-1),))
        a = torch.from_numpy(AM[ids]).to(DEV).unsqueeze(1)
        s0 = torch.from_numpy(S[ids]).to(DEV).unsqueeze(1)

        def pred_for(act):
            return F.layer_norm(predictor(
                z0n.reshape(len(ids), 256, -1).to(torch.bfloat16),
                act.to(torch.bfloat16),
                s0.to(torch.bfloat16),
            )[:, -256:].float(), (z0.size(-1),))

        p = pred_for(a)
        mse += ((p - ztn) ** 2).mean((1, 2)).cpu().tolist()
        l1 += (p - ztn).abs().mean((1, 2)).cpu().tolist()
        persist += ((z0n - ztn) ** 2).mean((1, 2)).cpu().tolist()
        losses = [((p - ztn) ** 2).mean((1, 2))]
        p0 = pred_for(torch.zeros_like(a))
        zero += ((p0 - ztn) ** 2).mean((1, 2)).cpu().tolist()
        losses.append(((p0 - ztn) ** 2).mean((1, 2)))
        pn = pred_for(-a)
        losses.append(((pn - ztn) ** 2).mean((1, 2)))
        for _ in range(nrand):
            other = rng.choice(pool, size=len(ids), replace=False)
            ar = torch.from_numpy(AM[other]).to(DEV).unsqueeze(1)
            pr = pred_for(ar)
            losses.append(((pr - ztn) ** 2).mean((1, 2)))
        t1, rm = rank_losses(losses)
        top1.append(t1); rankmean.append(rm)
        for k, idx in enumerate(ids):
            pixel.append(float(np.abs(frames[idx].astype(np.int16) - frames[idx + H].astype(np.int16)).mean()))
    out = dict(n=len(test_ids), mse=float(np.mean(mse)), l1=float(np.mean(l1)),
               persist=float(np.mean(persist)), zero=float(np.mean(zero)),
               rank_top1=float(np.mean(top1)), rank_mean=float(np.mean(rankmean)),
               pixel_mae=float(np.mean(pixel)))
    out["deltaR2"] = 1 - out["mse"] / out["persist"]
    out["zero_deltaR2"] = 1 - out["zero"] / out["persist"]
    out["action_effect_rel"] = (out["zero"] - out["mse"]) / max(out["zero"], 1e-9)
    return out


@torch.no_grad()
def eval_ar(predictor, A, S, feats, ep, eps, H, frames, batch=16, nrand=5, seed=0):
    rng = np.random.default_rng(seed)
    test_ids = np.array([i for i in range(len(S) - H) if eps[0] <= ep[i] <= eps[1] and ep[i + H] == ep[i]])
    pool = np.array([i for i in range(len(S) - H) if 0 <= ep[i] <= 402 and ep[i + H] == ep[i]])
    mse, l1, persist, zero = [], [], [], []
    top1, rankmean = [], []
    pixel = []
    for j in range(0, len(test_ids), batch):
        ids = test_ids[j:j + batch]
        z0 = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        zt = torch.from_numpy(np.asarray(feats[ids + H])).to(DEV).float()
        z0n = F.layer_norm(z0, (z0.size(-1),))
        ztn = F.layer_norm(zt, (zt.size(-1),))
        a = torch.stack([torch.from_numpy(A[ids + h]) for h in range(H)], 1).to(DEV)
        s0 = torch.from_numpy(S[ids]).to(DEV)

        p = rollout_h1(predictor, z0, s0, a)
        mse += ((p - ztn) ** 2).mean((1, 2)).cpu().tolist()
        l1 += (p - ztn).abs().mean((1, 2)).cpu().tolist()
        persist += ((z0n - ztn) ** 2).mean((1, 2)).cpu().tolist()
        losses = [((p - ztn) ** 2).mean((1, 2))]
        p0 = rollout_h1(predictor, z0, s0, torch.zeros_like(a))
        zero += ((p0 - ztn) ** 2).mean((1, 2)).cpu().tolist()
        losses.append(((p0 - ztn) ** 2).mean((1, 2)))
        pn = rollout_h1(predictor, z0, s0, -a)
        losses.append(((pn - ztn) ** 2).mean((1, 2)))
        for _ in range(nrand):
            other = rng.choice(pool, size=len(ids), replace=False)
            ar = torch.stack([torch.from_numpy(A[other + h]) for h in range(H)], 1).to(DEV)
            pr = rollout_h1(predictor, z0, s0, ar)
            losses.append(((pr - ztn) ** 2).mean((1, 2)))
        t1, rm = rank_losses(losses)
        top1.append(t1); rankmean.append(rm)
        for k, idx in enumerate(ids):
            pixel.append(float(np.abs(frames[idx].astype(np.int16) - frames[idx + H].astype(np.int16)).mean()))
    out = dict(n=len(test_ids), mse=float(np.mean(mse)), l1=float(np.mean(l1)),
               persist=float(np.mean(persist)), zero=float(np.mean(zero)),
               rank_top1=float(np.mean(top1)), rank_mean=float(np.mean(rankmean)),
               pixel_mae=float(np.mean(pixel)))
    out["deltaR2"] = 1 - out["mse"] / out["persist"]
    out["zero_deltaR2"] = 1 - out["zero"] / out["persist"]
    out["action_effect_rel"] = (out["zero"] - out["mse"]) / max(out["zero"], 1e-9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="1,2,3,4,6,8")
    ap.add_argument("--out", default=str(OUT / "summary.json"))
    ap.add_argument("--skip_ar", action="store_true")
    args = ap.parse_args()
    H = [int(x) for x in args.horizons.split(",")]
    meta = np.load(DATA / "meta_arrays.npz")
    S, A, ep = meta["state"], meta["action_droid"], meta["episode"]
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    frames = np.load(DATA / "frames_ext_256.npy", mmap_mode="r")
    ar_model = None if args.skip_ar else load_model(MODELS / "h1_macro_800.pt")
    summary = {}
    for h in H:
        AM, _ = build_macro(S, ep, h)
        model = load_model(MODELS / f"h{h}_macro_800.pt")
        rec = {
            "horizon": h,
            "seconds": h * 0.25,
            "control_steps": h * 5,
            "vla_chunk_equivalent": h * 0.25 / 1.6,
            "direct_val": eval_direct(model, AM, S, feats, ep, (403, 412), h, frames),
            "direct_test": eval_direct(model, AM, S, feats, ep, (413, 432), h, frames),
        }
        if ar_model is not None:
            rec["ar_val"] = eval_ar(ar_model, A, S, feats, ep, (403, 412), h, frames)
            rec["ar_test"] = eval_ar(ar_model, A, S, feats, ep, (413, 432), h, frames)
        summary[str(h)] = rec
        print("H", h, "direct_test", json.dumps(rec["direct_test"]), "ar_test", json.dumps(rec.get("ar_test", {})), flush=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
