"""Evaluate an action-conditioned V-JEPA 2-AC predictor checkpoint."""
import argparse
import json
import sys
import time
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
DEV = "cuda"


def euler_to_matrix(angles):
    cx, cy, cz = np.cos(angles[..., 0]), np.cos(angles[..., 1]), np.cos(angles[..., 2])
    sx, sy, sz = np.sin(angles[..., 0]), np.sin(angles[..., 1]), np.sin(angles[..., 2])
    return np.stack([
        np.stack([cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx], -1),
        np.stack([sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx], -1),
        np.stack([-sy, cy*sx, cy*cx], -1),
    ], -2)


def matrix_to_euler(R):
    pitch = np.arctan2(-R[..., 2, 0], np.sqrt(R[..., 2, 1]**2 + R[..., 2, 2]**2))
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([roll, pitch, yaw], -1)


def new_pose(pose, action):
    xyz = pose[:, :3] + action[:, :3]
    ang = matrix_to_euler(euler_to_matrix(action[:, 3:6]) @ euler_to_matrix(pose[:, 3:6]))
    return np.concatenate([xyz, ang, np.clip(pose[:, 6:7] + action[:, 6:7], 0, 1)], 1).astype(np.float32)


@torch.no_grad()
def rollout(predictor, z0, s0, actions, state_teacher=None, chunk=128):
    B, H, _ = actions.shape
    z_hist = F.layer_norm(z0.float(), (z0.size(-1),)).reshape(B, 256, -1)
    a_hist, s_hist = [], []
    state = s0.clone()
    for h in range(H):
        a_hist.append(actions[:, h].unsqueeze(1))
        sc = state_teacher[:, h] if state_teacher is not None else state
        s_hist.append(sc.unsqueeze(1))
        p = predictor(z_hist.to(torch.bfloat16), torch.cat(a_hist, 1).to(torch.bfloat16), torch.cat(s_hist, 1).to(torch.bfloat16))[:, -256:].float()
        p = F.layer_norm(p, (p.size(-1),))
        z_hist = torch.cat([z_hist, p.reshape(B, 256, -1)], 1)
        if state_teacher is None:
            state = torch.from_numpy(new_pose(state.cpu().numpy(), actions[:, h].cpu().numpy())).to(state.device)
    return z_hist[:, -256:]


def load(args):
    _, predictor = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(args.ckpt or CKPT, map_location="cpu", weights_only=False)
    if "predictor" in state:
        state = state["predictor"]
    predictor.load_state_dict(_clean_backbone_key(state), strict=True)
    predictor = predictor.cuda().to(torch.bfloat16).eval()
    return predictor


def run_split(predictor, feats, S, A, ep, eps, horizons, n=640, rank=False, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    epset = set(np.asarray(eps).tolist())
    res = {}
    for H in horizons:
        sel = []
        for i in range(len(S) - H):
            if ep[i] in epset and ep[i + H] == ep[i]:
                sel.append(i)
        if len(sel) > n:
            sel = rng.choice(sel, n, replace=False)
        sel = np.sort(np.array(sel))
        met = dict(mse=[], l1=[], persist=[], zero=[])
        ranks = []
        for j in range(0, len(sel), batch):
            ids = sel[j:j + batch]
            z0 = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
            zt = torch.from_numpy(np.asarray(feats[ids + H])).to(DEV).float()
            z0n = F.layer_norm(z0, (z0.size(-1),))
            ztn = F.layer_norm(zt, (zt.size(-1),))
            a = torch.stack([torch.from_numpy(A[ids + h]) for h in range(H)], 1).to(DEV)
            st = torch.stack([torch.from_numpy(S[ids + h]) for h in range(H)], 1).to(DEV)
            pred = rollout(predictor, z0n, st[:, 0], a)
            met["mse"] += ((pred - ztn)**2).mean((1, 2)).cpu().tolist()
            met["l1"] += (pred - ztn).abs().mean((1, 2)).cpu().tolist()
            met["persist"] += ((z0n - ztn)**2).mean((1, 2)).cpu().tolist()
            pred0 = rollout(predictor, z0n, st[:, 0], torch.zeros_like(a))
            met["zero"] += ((pred0 - ztn)**2).mean((1, 2)).cpu().tolist()
            if rank:
                losses = [((pred - ztn)**2).mean((1, 2))]
                for kind in ["zero", "neg", "swap"] + ["rand"] * 4:
                    if kind == "zero":
                        ac = torch.zeros_like(a)
                    elif kind == "neg":
                        ac = -a
                    elif kind == "swap":
                        ac = a.flip(1) if H > 1 else -a
                    else:
                        other_np = np.random.default_rng(seed + len(ranks) + 999 + j).integers(0, len(S) - H, size=len(ids))
                        ac = torch.stack([torch.from_numpy(A[other_np + h]) for h in range(H)], 1).to(DEV)
                    pj = rollout(predictor, z0n, st[:, 0], ac)
                    losses.append(((pj - ztn)**2).mean((1, 2)))
                lt = torch.stack(losses, 1)
                ranks += (lt.argsort(1) == 0).nonzero()[:, 1].float().add(1).cpu().tolist()
        o = {k: float(np.mean(v)) for k, v in met.items()}
        o["deltaR2"] = 1 - o["mse"] / o["persist"]
        o["zero_deltaR2"] = 1 - o["zero"] / o["persist"]
        o["action_effect_rel"] = (o["zero"] - o["mse"]) / max(o["zero"], 1e-9)
        if rank:
            o["rank_top1"] = float(np.mean(np.array(ranks) == 1))
            o["rank_mean"] = float(np.mean(ranks))
        res[str(H)] = o
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--horizons", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=640)
    ap.add_argument("--rank", action="store_true")
    args = ap.parse_args()
    H = [int(x) for x in args.horizons.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = True
    meta = np.load(DATA / "meta_arrays.npz")
    S, A, ep, task = meta["state"], meta["action_droid"], meta["episode"], meta["task"]
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    pred = load(args)
    out = {}
    for name, eps in [("val", np.arange(307, 383)), ("target", np.arange(384, 433)), ("demo", [383])]:
        out[name] = run_split(pred, feats, S, A, ep, eps, H, n=args.n, rank=args.rank)
        print(name, json.dumps(out[name]), flush=True)
    path = args.out or (DATA / f"eval_{Path(args.ckpt).stem if args.ckpt else 'zeroshot'}.json")
    Path(path).write_text(json.dumps(out, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
