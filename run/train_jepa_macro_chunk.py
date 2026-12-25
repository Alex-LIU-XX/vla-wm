"""Train a direct action-chunk V-JEPA 2-AC predictor.

The model sees z_t and the *net* 7D state change over H steps, and predicts
z_{t+H} in one shot.  This is the action-block counterpart of the one-step
rollout baseline (which is the H=1 model rolled out autoregressively).

Dataset protocol for the chunk-size study:
  train: episodes 0..402
  val:   episodes 403..412
  test:  episodes 413..432
All episodes are from the same 10-task LIBERO-goal collection; target task 9
episodes 383..432 are split across train/val/test so the study uses lots of
data rather than a one-demo fine-tune.
"""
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
from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT = Path("/mnt/data/wm_robust_vla_weights/jepa_ac_chunk_study")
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


def load_predictor():
    _, predictor = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    predictor.load_state_dict(_clean_backbone_key(state["predictor"]), strict=True)
    return predictor.cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    H = args.horizon
    name = args.name or f"h{H}_macro_800"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta = np.load(DATA / "meta_arrays.npz")
    S, ep = meta["state"], meta["episode"]
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")

    # net state change for every valid H-step window
    N = len(S)
    AM = np.zeros((N, 7), dtype=np.float32)
    valid_any = np.zeros(N, dtype=bool)
    for j in range(0, N, 4096):
        k = min(j + 4096, N)
        idx = np.arange(j, k)
        idx = idx[idx + H < N]
        ok = ep[idx + H] == ep[idx]
        idx = idx[ok]
        if len(idx):
            AM[idx] = macro_action(S[idx], S[idx + H])
            valid_any[idx] = True

    train_ids = np.array([i for i in range(N - H) if valid_any[i] and ep[i] <= 402])
    print("train transitions", len(train_ids), "horizon", H, "seconds", H * 0.25, flush=True)

    predictor = load_predictor()
    for p in predictor.parameters():
        p.requires_grad_(True)
    predictor.train()
    opt = torch.optim.AdamW(predictor.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total = args.steps
    warm = min(100, total // 10)

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = np.random.default_rng(args.seed)
    log = []
    t0 = time.time()
    for step in range(1, total + 1):
        ids = rng.choice(train_ids, args.batch, replace=False)
        z0 = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        zt = torch.from_numpy(np.asarray(feats[ids + H])).to(DEV).float()
        z0n = F.layer_norm(z0, (z0.size(-1),)).reshape(args.batch, 256, z0.size(-1))
        ztn = F.layer_norm(zt, (zt.size(-1),))
        a = torch.from_numpy(AM[ids]).to(DEV).unsqueeze(1)
        s0 = torch.from_numpy(S[ids]).to(DEV).unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = predictor(z0n, a, s0)[:, -256:]
        pred = F.layer_norm(pred.float(), (pred.size(-1),))
        loss = (pred - ztn).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            log.append({"step": step, "loss": float(loss.item())})
            print(f"step {step} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} sec {time.time()-t0:.0f}", flush=True)
    torch.save(predictor.state_dict(), OUT / f"{name}.pt")
    (DATA / "chunk_study").mkdir(exist_ok=True)
    (DATA / "chunk_study" / f"train_h{H}.json").write_text(json.dumps(log, indent=2))
    print("saved", OUT / f"{name}.pt", "sec", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
