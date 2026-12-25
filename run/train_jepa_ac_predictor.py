"""Fine-tune the V-JEPA 2-AC action-conditioned predictor on LIBERO-goal.

Encoder is frozen; features are precomputed. Training uses one-step
action-conditioned prediction (z_t,a_t,s_t -> z_{t+1}) and optionally an AR
horizon-2 objective. Train episodes: 0..306 plus target demo 383. Validation:
307..382. Target held-out: 384..432.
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
def _rope_dtype_fix(x, pos):
    return _orig_rope(x, pos.to(x.dtype))
_vj_mod.rotate_queries_or_keys = _rope_dtype_fix

CKPT = "/mnt/data/wm_robust_vla_weights/vjepa2_ac/vjepa2-ac-vitg.pt"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
OUT = Path("/mnt/data/wm_robust_vla_weights/jepa_ac_finetune")
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"


def load_predictor():
    _, predictor = vjepa2_ac_vit_giant(pretrained=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    predictor.load_state_dict(_clean_backbone_key(state["predictor"]), strict=True)
    return predictor.cuda()


@torch.no_grad()
def eval_split(predictor, feats, S, A, split_eps, horizon=2, max_batches=80, batch=16, rank=False):
    # use episodes with 3 frames for horizon 2; 2 frames for horizon 1
    eps = set(np.asarray(split_eps).tolist())
    sel = [i for i in range(len(S) - 1) if S_ep[i] in eps and S_ep[i + 1] in eps]
    if horizon == 2:
        sel = [i for i in sel if i + 2 < len(S) and S_ep[i + 2] == S_ep[i]]
    # subsample evenly
    if len(sel) > max_batches * batch:
        idx = np.linspace(0, len(sel) - 1, max_batches * batch).astype(int)
        sel = [sel[j] for j in idx]
    rng = np.random.default_rng(0)
    mets = dict(n=len(sel), mse=[], l1=[], persist=[], zero=[])
    ranks = []
    for j in range(0, len(sel), batch):
        ids = np.array(sel[j:j + batch])
        z0 = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        zt = torch.from_numpy(np.asarray(feats[ids + horizon])).to(DEV).float()
        z0n = F.layer_norm(z0, (z0.size(-1),))
        ztn = F.layer_norm(zt, (zt.size(-1),))
        a = torch.stack([torch.from_numpy(A[np.minimum(ids + h, len(A) - 1)]) for h in range(horizon)], 1).to(DEV)
        st = torch.stack([torch.from_numpy(S[np.minimum(ids + h, len(S) - 1)]) for h in range(horizon)], 1).to(DEV)
        # AR roll states
        z_hist = z0n.reshape(len(ids), 256, z0n.size(-1))
        s_cur = st[:, 0].clone()
        s_hist = []
        a_hist = []
        for h in range(horizon):
            s_hist.append(s_cur.unsqueeze(1))
            a_hist.append(a[:, h].unsqueeze(1))
            p = predictor(z_hist, torch.cat(a_hist, 1), torch.cat(s_hist, 1))[:, -256:]
            p = F.layer_norm(p.float(), (p.size(-1),))
            z_hist = torch.cat([z_hist, p.reshape(len(ids), 256, -1)], 1)
            # roll state with true action
            s_cur = torch.from_numpy(compute_new_pose_np(s_cur.cpu().numpy(), a[:, h].cpu().numpy())).to(DEV)
        pred = z_hist[:, -256:]
        mse = ((pred - ztn) ** 2).mean((1, 2))
        mets["mse"] += mse.cpu().tolist()
        mets["l1"] += (pred - ztn).abs().mean((1, 2)).cpu().tolist()
        mets["persist"] += ((z0n - ztn) ** 2).mean((1, 2)).cpu().tolist()
        pred0 = F.layer_norm(z0n, (z0n.size(-1),))  # placeholder
        # zero-action rollout
        z_hist = z0n.reshape(len(ids), 256, z0n.size(-1))
        s_cur = st[:, 0].clone()
        s_hist, a_hist = [], []
        for h in range(horizon):
            s_hist.append(s_cur.unsqueeze(1))
            a_hist.append(torch.zeros_like(a[:, h]).unsqueeze(1))
            p = predictor(z_hist, torch.cat(a_hist, 1), torch.cat(s_hist, 1))[:, -256:]
            p = F.layer_norm(p.float(), (p.size(-1),))
            z_hist = torch.cat([z_hist, p.reshape(len(ids), 256, -1)], 1)
            s_cur = torch.from_numpy(compute_new_pose_np(s_cur.cpu().numpy(), np.zeros_like(a[:, h].cpu().numpy()))).to(DEV)
        pred0 = z_hist[:, -256:]
        mets["zero"] += ((pred0 - ztn) ** 2).mean((1, 2)).cpu().tolist()
        if rank:
            # true, zero, negative, random candidates
            ks = 8
            losses = [((pred - ztn) ** 2).mean((1, 2))]
            for kind in ["zero", "neg", "swap"] + ["rand"] * 4:
                if kind == "zero":
                    ac = torch.zeros_like(a)
                elif kind == "neg":
                    ac = -a
                elif kind == "swap":
                    ac = a.flip(1) if horizon > 1 else -a
                else:
                    other = torch.from_numpy(np.random.default_rng(j + len(ranks) + 100).integers(0, len(S), size=len(ids))).long()
                    ac = a[other]
                z_hist = z0n.reshape(len(ids), 256, z0n.size(-1))
                s_cur = st[:, 0].clone()
                s_hist, a_hist = [], []
                for h in range(horizon):
                    s_hist.append(s_cur.unsqueeze(1))
                    a_hist.append(ac[:, h].unsqueeze(1))
                    p = predictor(z_hist, torch.cat(a_hist, 1), torch.cat(s_hist, 1))[:, -256:]
                    p = F.layer_norm(p.float(), (p.size(-1),))
                    z_hist = torch.cat([z_hist, p.reshape(len(ids), 256, -1)], 1)
                    s_cur = torch.from_numpy(compute_new_pose_np(s_cur.cpu().numpy(), ac[:, h].cpu().numpy())).to(DEV)
                losses.append(((z_hist[:, -256:] - ztn) ** 2).mean((1, 2)))
            loss_t = torch.stack(losses, 1)
            ranks += (loss_t.argsort(1) == 0).nonzero()[:, 1].float().add(1).cpu().tolist()
    out = {k: float(np.mean(v)) for k, v in mets.items()}
    out["deltaR2"] = 1 - out["mse"] / out["persist"]
    out["zero_deltaR2"] = 1 - out["zero"] / out["persist"]
    if rank:
        out["rank_top1"] = float(np.mean(np.array(ranks) == 1))
        out["rank_mean"] = float(np.mean(ranks))
    return out


# copied from probe to avoid import side effects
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


def compute_new_pose_np(pose, action):
    xyz = pose[:, :3] + action[:, :3]
    ang = matrix_to_euler(euler_to_matrix(action[:, 3:6]) @ euler_to_matrix(pose[:, 3:6]))
    grip = np.clip(pose[:, 6:7] + action[:, 6:7], 0.0, 1.0)
    return np.concatenate([xyz, ang, grip], 1).astype(np.float32)


def main():
    global S_ep
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--rank_eval", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--name", default="onestep_demo383")
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta = np.load(DATA / "meta_arrays.npz")
    S, A, ep = meta["state"], meta["action_droid"], meta["episode"]
    S_ep = ep
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")

    # transition ids
    valid = np.where(meta["valid_next"])[0]
    valid = valid[np.isin(ep[valid], np.r_[np.arange(0, 307), [383]])]
    print("train transitions", len(valid), flush=True)

    predictor = load_predictor()
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        predictor.load_state_dict(state, strict=True)
        print("resumed", args.resume, flush=True)
    # freeze? full predictor trainable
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

    rng = np.random.default_rng(0)
    log = []
    t0 = time.time()
    best = -1e9
    best_path = OUT / f"{args.name}_best.pt"
    last_path = OUT / f"{args.name}_last.pt"

    for step in range(1, args.steps + 1):
        ids = rng.choice(valid, args.batch, replace=False)
        z0 = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        z1 = torch.from_numpy(np.asarray(feats[ids + 1])).to(DEV).float()
        a0 = torch.from_numpy(A[ids]).to(DEV).unsqueeze(1)
        s0 = torch.from_numpy(S[ids]).to(DEV).unsqueeze(1)
        z0n = F.layer_norm(z0, (z0.size(-1),)).reshape(args.batch, 256, z0.size(-1))
        z1n = F.layer_norm(z1, (z1.size(-1),))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = predictor(z0n, a0, s0)[:, -256:]
        pred = F.layer_norm(pred.float(), (pred.size(-1),))
        loss = (pred - z1n).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} sec {time.time()-t0:.0f}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            predictor.eval()
            val1 = eval_split(predictor, feats, S, A, np.arange(307, 383), horizon=1, max_batches=40)
            val2 = eval_split(predictor, feats, S, A, np.arange(307, 383), horizon=2, max_batches=40, rank=args.rank_eval)
            tgt1 = eval_split(predictor, feats, S, A, np.arange(384, 433), horizon=1, max_batches=40)
            tgt2 = eval_split(predictor, feats, S, A, np.arange(384, 433), horizon=2, max_batches=40, rank=args.rank_eval)
            rec = dict(step=step, loss=float(loss.item()), val_h1=val1, val_h2=val2, target_h1=tgt1, target_h2=tgt2)
            log.append(rec)
            print("EVAL", json.dumps(rec), flush=True)
            score = val2["deltaR2"] + 0.5 * val1["deltaR2"]
            if score > best:
                best = score
                torch.save(predictor.state_dict(), best_path)
                print("saved best", best_path, "score", score, flush=True)
            torch.save(predictor.state_dict(), last_path)
            Path("/mnt/data/wm_robust_vla_data/jepa_ac").joinpath(f"finetune_{args.name}_log.json").write_text(json.dumps(log, indent=2))
            predictor.train()
    print("done", round(time.time() - t0, 1), "sec best", best, flush=True)


if __name__ == "__main__":
    main()
